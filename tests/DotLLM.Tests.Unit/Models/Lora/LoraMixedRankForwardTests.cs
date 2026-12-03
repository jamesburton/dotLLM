using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Runtime adapters whose sites have DIFFERENT ranks and scales (PEFT <c>rank_pattern</c> / <c>alpha_pattern</c> / rsLoRA, GGUF tensors of different ranks; #2172) on the CPU
/// dense host, against an independently written merged-weights oracle: an identical model whose base weights are <c>W + scale * A_up * B_down</c> per adapted site, run without an
/// adapter. The adapter holds a rank-16 site (the AVX-512 stage-2 fast path), smaller ranks, and sites with their own scale; nothing is padded to the largest rank.
/// </summary>
public sealed class LoraMixedRankForwardTests : IDisposable
{
    private const int Hidden = 32, Heads = 2, HeadDim = 16, Inter = 48, Vocab = 24, Layers = 2;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-lora-mixed-{Guid.NewGuid():N}");

    public LoraMixedRankForwardTests() => Directory.CreateDirectory(_scratch);

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best effort */ } }

    private static readonly (string Proj, string Weight, int In, int Out)[] Sites =
    [
        ("q_proj", "self_attn.q_proj", Hidden, Heads * HeadDim),
        ("k_proj", "self_attn.k_proj", Hidden, Heads * HeadDim),
        ("v_proj", "self_attn.v_proj", Hidden, Heads * HeadDim),
        ("o_proj", "self_attn.o_proj", Heads * HeadDim, Hidden),
        ("gate_proj", "mlp.gate_proj", Hidden, Inter),
        ("up_proj", "mlp.up_proj", Hidden, Inter),
        ("down_proj", "mlp.down_proj", Inter, Hidden),
    ];

    // Per-site rank and scale; rank 16 (fast-path rank) next to 1, 2, 3, 5, 6, 7; the scales differ per site and per layer.
    private static int RankOf(int layer, string proj) => proj switch
    {
        "q_proj" => layer == 0 ? 16 : 6,
        "k_proj" => 2,
        "v_proj" => 1,
        "o_proj" => 3,
        "gate_proj" => 5,
        "up_proj" => layer == 0 ? 7 : 16,
        _ => 2,
    };

    private static float ScaleOf(int layer, string proj) => 0.25f + 0.17f * ((proj.Length + layer * 3) % 5);

    private static float[] Random(Random rng, int n, float s) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * s)).ToArray();

    private sealed record Built(TransformerModel Model, IDisposable Source);

    private ModelConfig Config() => new()
    {
        Architecture = Architecture.Llama, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads,
        HeadDim = HeadDim, MaxSequenceLength = 64, NormEpsilon = 1e-5f, RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.Norm),
    };

    private Built BuildModel(Dictionary<(int Layer, string Proj), float[]>? mergedDelta, float deltaWeight)
    {
        var rng = new Random(42);
        var b = new SafetensorsFixtureBuilder();
        b.AddFloat32("model.embed_tokens.weight", [Vocab, Hidden], Random(rng, Vocab * Hidden, 0.2f));
        b.AddFloat32("model.norm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
        for (int l = 0; l < Layers; l++)
        {
            b.AddFloat32($"model.layers.{l}.input_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            b.AddFloat32($"model.layers.{l}.post_attention_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            foreach (var (proj, wname, inDim, outDim) in Sites)
            {
                float[] w = Random(rng, inDim * outDim, 0.15f);   // same draws whichever model is built: the rng order is fixed
                if (mergedDelta is not null)
                    for (int i = 0; i < w.Length; i++) w[i] += deltaWeight * mergedDelta[(l, proj)][i];
                b.AddFloat32($"model.layers.{l}.{wname}.weight", [outDim, inDim], w);
            }
        }
        b.AddFloat32("lm_head.weight", [Vocab, Hidden], Random(rng, Vocab * Hidden, 0.2f));
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        b.WriteTo(path);
        var file = SafetensorsFile.Open(path);
        return new Built(TransformerModel.LoadFromSafetensors(file, Config()), file);
    }

    /// <summary>The mixed-rank adapter plus, per site, the dense delta scale * A_up * B_down computed independently in double.</summary>
    private static unsafe (LoraAdapter Adapter, Dictionary<(int, string), float[]> Delta) BuildAdapter()
    {
        var rng = new Random(7);
        int maxRank = 16;
        var adapter = new LoraAdapter("mixed", maxRank, alpha: maxRank * 0.5f, Sites.Select(s => s.Proj).ToArray());   // adapter-level scale 0.5, used by sites with no override
        var delta = new Dictionary<(int, string), float[]>();
        for (int l = 0; l < Layers; l++)
            foreach (var (proj, _, inDim, outDim) in Sites)
            {
                int r = RankOf(l, proj);
                float scale = ScaleOf(l, proj);
                float[] bDown = Random(rng, r * inDim, 0.3f), aUp = Random(rng, outDim * r, 0.3f);
                nint bH = LoraAdapter.AllocAligned(bDown.Length), aH = LoraAdapter.AllocAligned(aUp.Length);
                bDown.CopyTo(new Span<float>((void*)bH, bDown.Length));
                aUp.CopyTo(new Span<float>((void*)aH, aUp.Length));
                bool uniform = r == maxRank && Math.Abs(scale - 0.5f) < 1e-9f;
                adapter.AddLayerWeights(l, proj, new LoraLayerWeights(aH, bH, inDim, outDim, SiteRank: r == maxRank ? 0 : r, SiteScale: uniform ? float.NaN : scale));
                var d = new float[outDim * inDim];
                for (int o = 0; o < outDim; o++)
                    for (int i = 0; i < inDim; i++)
                    {
                        double acc = 0;
                        for (int k = 0; k < r; k++) acc += (double)aUp[o * r + k] * bDown[k * inDim + i];
                        d[o * inDim + i] = (float)(acc * scale);
                    }
                delta[(l, proj)] = d;
            }
        return (adapter, delta);
    }

    private static unsafe float[] Logits(TransformerModel m, ILoraAdapter? adapter, int[] tokens)
    {
        int[] pos = Enumerable.Range(0, tokens.Length).ToArray();
        using var t = m.Forward(tokens, pos, deviceId: -1, kvCache: null, adapter: adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();
    }

    private static void AssertClose(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        float peak = expected.Max(MathF.Abs), worst = 0;
        for (int i = 0; i < expected.Length; i++) worst = MathF.Max(worst, MathF.Abs(expected[i] - actual[i]));
        Assert.True(worst <= 2e-4f * MathF.Max(1f, peak), $"{what}: max |merged - runtime| = {worst:E3} against peak {peak:E3}");
    }

    [Fact]
    public void MixedRankMixedScaleAdapter_MatchesMergedWeights_Prefill()
    {
        var (adapter, delta) = BuildAdapter();
        using var _ = adapter;
        var runtime = BuildModel(null, 0);
        var merged = BuildModel(delta, 1f);
        try
        {
            int[] tokens = [1, 5, 9, 3, 7];
            float[] expected = Logits(merged.Model, null, tokens);
            float[] actual = Logits(runtime.Model, adapter, tokens);
            // Guard: the adapter must actually move the logits, or a skipped / wrong-rank delta would pass trivially.
            float[] baseLogits = Logits(runtime.Model, null, tokens);
            float moved = expected.Zip(baseLogits, (e, b) => MathF.Abs(e - b)).Max();
            Assert.True(moved > 1e-2f, $"fixture too weak: adapter moves logits by only {moved:E3}");
            AssertClose(expected, actual, "prefill");
        }
        finally { runtime.Model.Dispose(); runtime.Source.Dispose(); merged.Model.Dispose(); merged.Source.Dispose(); }
    }

    [Fact]
    public void Stage2Prewarm_BuildsTheTransposedACacheOnlyForRank16Sites()
    {
        // The AVX-512 stage-2 fast path is rank 16 only (#2172: gated per site, not on the adapter's maximum rank). Prewarm must build the F32 transposed-A for exactly the rank-16
        // sites: building it for a rank-3 site would read outputDim*16 floats from a buffer of outputDim*3 (an out-of-bounds read) and allocate FP32 storage that is never used.
        var (adapter, _) = BuildAdapter();
        using var _a = adapter;
        int rank16Sites = 0;
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
            if (((ILoraAdapter)adapter).RankFor(in w) == 16) rank16Sites++;
        Assert.True(rank16Sites >= 2);
        int built = DotLLM.Cpu.Kernels.LoraStage2.PrewarmAdapter(adapter);
        Assert.Equal(DotLLM.Cpu.Kernels.LoraStage2.IsAvx512FastPathSupported ? rank16Sites : 0, built);
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
            if (((ILoraAdapter)adapter).RankFor(in w) != 16)
                Assert.Equal(0, adapter.GetLayerWeights(layer, proj)!.Value.ATransposedHandle);
    }

    [Fact]
    public void BlendWeightedMixedRankAdapter_MatchesMergedWeightsAtThatWeight()
    {
        var (adapter, delta) = BuildAdapter();
        using var _ = adapter;
        var runtime = BuildModel(null, 0);
        var merged = BuildModel(delta, 0.5f);
        try
        {
            int[] tokens = [2, 4, 6, 8];
            var view = new ScaledLoraAdapter(adapter, 0.5f);   // `--lora x=0.5`
            AssertClose(Logits(merged.Model, null, tokens), Logits(runtime.Model, view, tokens), "weighted");
        }
        finally { runtime.Model.Dispose(); runtime.Source.Dispose(); merged.Model.Dispose(); merged.Source.Dispose(); }
    }

    [Fact]
    public void StackedMixedRankAdapters_MatchesMergedWeightsOfTheirSum()
    {
        var (adapter, delta) = BuildAdapter();
        using var _ = adapter;
        using var composite = LoraComposer.Compose([(adapter, 1f), (adapter, 0.5f)], Config());
        var runtime = BuildModel(null, 0);
        var merged = BuildModel(delta, 1.5f);   // 1.0 + 0.5 of the same adapter
        try
        {
            int[] tokens = [3, 1, 4, 1, 5];
            AssertClose(Logits(merged.Model, null, tokens), Logits(runtime.Model, composite, tokens), "stacked");
        }
        finally { runtime.Model.Dispose(); runtime.Source.Dispose(); merged.Model.Dispose(); merged.Source.Dispose(); }
    }
}
