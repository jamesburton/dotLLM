using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.Lfm2Moe;

/// <summary>
/// CPU-asserted router margins for the LFM2-MoE LoRA fixture (<see cref="DotLLM.Tests.Unit.Vulkan.VulkanLfm2LoraTests.Build"/>): the smallest gap, over every (layer, token) a run
/// routes, between the K-th and (K+1)-th largest SELECTION score <c>sigmoid(logit) + selection_bias</c> (the quantity top-k is taken on). Two hosts whose router inputs drift
/// apart by a last-bit amount resolve a near-tie differently, which flips an expert and moves the logits by far more than any LoRA error; a GPU-vs-CPU effect comparison
/// is only meaningful when every gap of the base and the adapted run exceeds <see cref="Margin"/>.
/// </summary>
internal static unsafe class Lfm2RouterMargin
{
    /// <summary>
    /// Required gap. The fixture's base prefill has a smallest gap of 4.1e-3 and every Vulkan / CUDA MoE effect test on that base passes, so the router drift is below it;
    /// 2e-3 leaves half of it. (The first Radeon run of the router-selection test failed with an adapted gap of 8.3e-5.)
    /// </summary>
    public const float Margin = 2e-3f;

    private sealed class Gap(IReadOnlyDictionary<int, float[]> biasByLayer) : MoeRoutingProbe.ILogitsSink
    {
        public float MinGap = float.PositiveInfinity;
        public void Record(int layer, int token, int topK, ReadOnlySpan<float> logits)
        {
            var bias = biasByLayer[layer];
            Span<float> score = stackalloc float[logits.Length];
            for (int e = 0; e < logits.Length; e++) score[e] = 1f / (1f + MathF.Exp(-logits[e])) + bias[e];
            score.Sort();
            MinGap = MathF.Min(MinGap, score[^topK] - score[^(topK + 1)]);
        }
    }

    private sealed class Sel : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    /// <summary>The per-layer selection bias (<c>blk.{l}.exp_probs_b.bias</c>) of the GGUF <paramref name="ggufBytes"/>, written to <paramref name="dir"/>.</summary>
    public static Dictionary<int, float[]> Biases(byte[] ggufBytes, string dir, int[] moeLayers, int numExperts)
    {
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, $"bias-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, ggufBytes);
        try
        {
            using var g = GgufFile.Open(path);
            var biases = new Dictionary<int, float[]>();
            foreach (int layer in moeLayers)
                biases[layer] = new ReadOnlySpan<float>((void*)g.TensorDataPointer($"blk.{layer}.exp_probs_b.bias"), numExperts).ToArray();
            return biases;
        }
        finally { File.Delete(path); }
    }

    private static void RunCpu(Lfm2MoeTransformerModel cpu, ILoraAdapter? ad, bool decode)
    {
        cpu.ResetSequenceState();
        if (!decode) { using (((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, ad)) { } return; }
        using var kv = new SimpleKvCache(cpu.AttentionLayerCount, 2, 8, 32);
        using (((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, kv, ad)) { }
        using (((IModel)cpu).Forward([3], [3], -1, kv, ad)) { }
    }

    /// <summary>
    /// On the CPU model: selections <paramref name="ad"/> moves (of how many), and the smallest selection gap of the base and of the adapted run, for the uncached
    /// prefill <c>[1, 4, 7]</c> or (<paramref name="decode"/>) the cached prefill plus the decode token <c>3</c> at position 3.
    /// </summary>
    public static (int Changed, int Selections, float BaseGap, float AdaptedGap) Measure(Lfm2MoeTransformerModel cpu, ILoraAdapter ad, IReadOnlyDictionary<int, float[]> biases, bool decode)
    {
        var baseSel = new Sel(); var adSel = new Sel();
        var baseGap = new Gap(biases); var adGap = new Gap(biases);
        try
        {
            MoeRoutingProbe.Sink = baseSel; MoeRoutingProbe.LogitsSink = baseGap;
            RunCpu(cpu, null, decode);
            MoeRoutingProbe.Sink = adSel; MoeRoutingProbe.LogitsSink = adGap;
            RunCpu(cpu, ad, decode);
        }
        finally { MoeRoutingProbe.Sink = null; MoeRoutingProbe.LogitsSink = null; }
        static HashSet<(int, int, int)> Set(Sel s) => s.Calls.SelectMany((c, call) => Enumerable.Range(0, c.Length / 2).SelectMany(tok => new[] { (call, tok, c[tok * 2]), (call, tok, c[tok * 2 + 1]) })).ToHashSet();
        var b = Set(baseSel);
        return (b.Except(Set(adSel)).Count(), b.Count, baseGap.MinGap, adGap.MinGap);
    }

    /// <summary>
    /// The first adapter <paramref name="make"/>(seed), seed = <paramref name="firstSeed"/>, <paramref name="firstSeed"/> + 1, ..., whose base and adapted runs keep every selection
    /// gap &gt;= <see cref="Margin"/> (and, with <paramref name="requireMoved"/>, that moves at least one selection). Every seed tried is logged; none found is an assertion failure
    /// that lists them.
    /// </summary>
    public static LoraAdapter Pick(Func<int, LoraAdapter> make, int firstSeed, Lfm2MoeTransformerModel cpu, IReadOnlyDictionary<int, float[]> biases, bool decode, bool requireMoved, Action<string> log)
    {
        var tried = new List<string>();
        for (int seed = firstSeed; seed < firstSeed + 40; seed++)
        {
            var ad = make(seed);
            var m = Measure(cpu, ad, biases, decode);
            string line = $"router margin, seed {seed}{(decode ? " (prefill + decode)" : "")}: moved {m.Changed} of {m.Selections} selections, min selection gap base {m.BaseGap:E3}, adapted {m.AdaptedGap:E3} (margin {Margin:E1})";
            log(line);
            tried.Add(line);
            if (m.BaseGap >= Margin && m.AdaptedGap >= Margin && (!requireMoved || m.Changed > 0)) return ad;
        }
        throw new Xunit.Sdk.XunitException("no adapter kept every selection gap above the margin: " + string.Join("; ", tried));
    }
}
