using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Lfm2Moe;

/// <summary>
/// Router LoRA on the CPU LFM2-MoE model (#2210) with a router that has room to change its SELECTION (4 experts, top 2): the same adapter merged into the F32 router weight must give the same
/// logits, and the adapter must actually move expert selections (otherwise a delta applied after the top-k would pass too). CPU only; the fixture is the Vulkan test's five-layer model with Q4_0 routed banks.
/// </summary>
[Collection("MoeRoutingProbe")]   // the routing probe is process-global: any MoE forward in a parallel class would land in this class's tap
public sealed unsafe class Lfm2RouterLoraTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-lfm2-router-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _owned = [];

    public void Dispose()
    {
        foreach (var d in Enumerable.Reverse(_owned)) d.Dispose();
        if (Directory.Exists(_dir)) Directory.Delete(_dir, true);
    }

    private Lfm2MoeTransformerModel Load(string name, Func<string, float[], float[]>? edit = null)
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, VulkanLfm2LoraTests.Build(edit));
        var gguf = GgufFile.Open(path); _owned.Add(gguf);
        var m = Lfm2MoeTransformerModel.LoadFromGguf(gguf, VulkanLfm2LoraTests.Config); _owned.Add(m);
        return m;
    }

    private LoraAdapter RouterAdapter(int rank, float alpha, int seed = 2210)
    {
        var ad = new LoraAdapter("router", rank, alpha, ["mlp.gate"]);
        foreach (int layer in new[] { 2, 3, 4 })
        {
            var rng = new Random(seed + layer);
            nint a = LoraAdapter.AllocAligned(4L * rank), b = LoraAdapter.AllocAligned(32L * rank);
            for (int i = 0; i < 4 * rank; i++) ((float*)a)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
            for (int i = 0; i < 32 * rank; i++) ((float*)b)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
            ad.AddLayerWeights(layer, "mlp.gate", new LoraLayerWeights(a, b, 32, 4));
        }
        _owned.Add(ad);
        return ad;
    }

    private static Func<string, float[], float[]> MergeRouter(LoraAdapter ad) => (name, values) =>
    {
        foreach (int layer in new[] { 2, 3, 4 })
        {
            if (name != $"blk.{layer}.ffn_gate_inp.weight") continue;
            float* a = (float*)ad.GetLayerWeights(layer, "mlp.gate")!.Value.AHandle, b = (float*)ad.GetLayerWeights(layer, "mlp.gate")!.Value.BHandle;
            float scale = ad.Alpha / ad.Rank;
            for (int o = 0; o < 4; o++)
                for (int i = 0; i < 32; i++)
                {
                    float acc = 0;
                    for (int r = 0; r < ad.Rank; r++) acc += a[o * ad.Rank + r] * b[r * 32 + i];
                    values[o * 32 + i] += scale * acc;
                }
        }
        return values;
    };

    private sealed class Tap : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }
    private static float MaxDiff(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();

    private static readonly int[] Prompt = [1, 4, 7, 2, 9];
    private static readonly int[] Pos = [0, 1, 2, 3, 4];

    [Fact]
    public void RouterDeltaJoinsBeforeTopK_MatchesTheMergedRouter_AndMovesSelections()
    {
        var model = Load("base.gguf");
        var ad = RouterAdapter(4, 12f);
        var merged = Load("merged.gguf", MergeRouter(ad));
        var baseTap = new Tap(); var adTap = new Tap();
        float[] baseline, runtime, expected;
        try
        {
            MoeRoutingProbe.Sink = baseTap; model.ResetSequenceState();
            baseline = Rows(((IModel)model).Forward(Prompt, Pos, -1, null, null));
            MoeRoutingProbe.Sink = adTap; model.ResetSequenceState();
            runtime = Rows(((IModel)model).Forward(Prompt, Pos, -1, null, ad));
            MoeRoutingProbe.Sink = null; merged.ResetSequenceState();
            expected = Rows(merged.Forward(Prompt, Pos, -1));
        }
        finally { MoeRoutingProbe.Sink = null; }
        static HashSet<(int, int, int)> Sel(Tap t) => t.Calls.SelectMany((c, call) => Enumerable.Range(0, c.Length / 2).SelectMany(tok => new[] { (call, tok, c[tok * 2]), (call, tok, c[tok * 2 + 1]) })).ToHashSet();
        int moved = Sel(baseTap).Except(Sel(adTap)).Count();
        float effect = MaxDiff(expected, baseline), err = MaxDiff(expected, runtime);
        output.WriteLine($"router adapter moved {moved} of {Sel(baseTap).Count} (layer, token, expert) selections; effect {effect:E3}, runtime-vs-merged error {err:E3}");
        Assert.True(moved > 0, "no selection moved: a delta applied after the top-k would pass this test too");
        Assert.True(effect > 1e-2f);
        Assert.True(err < 1e-4f, $"runtime vs merged router: {err:E3}");
        Assert.Equal(Sel(adTap), Sel(MergedTap(merged)));   // identical selections, not just close logits
    }

    private static Tap MergedTap(Lfm2MoeTransformerModel merged)
    {
        var t = new Tap();
        try { MoeRoutingProbe.Sink = t; merged.ResetSequenceState(); Rows(merged.Forward(Prompt, Pos, -1)); }
        finally { MoeRoutingProbe.Sink = null; }
        return t;
    }

    [Fact]
    public void SkipRouterMutant_FailsTheMergedOracle_AndZeroScaleIsBitIdentical()
    {
        var model = Load("base.gguf");
        var ad = RouterAdapter(4, 12f);
        var merged = Load("merged.gguf", MergeRouter(ad));
        merged.ResetSequenceState();
        float[] expected = Rows(merged.Forward(Prompt, Pos, -1));
        model.LoraMut = Lfm2MoeTransformerModel.LoraMutantCpu.SkipRouter;
        model.ResetSequenceState();
        float err = MaxDiff(expected, Rows(((IModel)model).Forward(Prompt, Pos, -1, null, ad)));
        output.WriteLine($"SkipRouter: error {err:E3}");
        Assert.True(err > 1e-2f);
        model.LoraMut = Lfm2MoeTransformerModel.LoraMutantCpu.None;
        model.ResetSequenceState();
        float[] baseline = Rows(model.Forward(Prompt, Pos, -1));
        model.ResetSequenceState();
        Assert.Equal(baseline, Rows(((IModel)model).Forward(Prompt, Pos, -1, null, RouterAdapter(4, 0f))));
    }
}
