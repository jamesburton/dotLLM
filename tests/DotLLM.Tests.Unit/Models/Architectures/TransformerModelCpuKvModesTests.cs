using DotLLM.Core.Attention;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Model-level gate for the CPU KV storage modes (#978, #1120) on a real GGUF: the dense <see cref="TransformerModel"/>
/// reads an F16 <see cref="SimpleKvCache"/> and a Q8_0 <see cref="QuantizedKvCache"/> (int8 QK^T) through its cached
/// attention dispatch, and the decode logits stay within the format's error against the F32 cache while differing from
/// it (so the dispatch provably took the narrower path). Also checks the engine default picks F16 for this model.
/// </summary>
[Collection("CpuKvInt8Qk")]
public sealed unsafe class TransformerModelCpuKvModesTests
{
    private readonly ITestOutputHelper _out;
    public TransformerModelCpuKvModesTests(ITestOutputHelper output) => _out = output;

    private static string? FindSmolLm()
        => TestFixtureResolver.ResolveFile([], "QuantFactory", "SmolLM-135M-GGUF", ["SmolLM-135M.Q8_0.gguf", "SmolLM-135M.Q4_K_M.gguf"], null).Path
           ?? TestFixtureResolver.ResolveFile([], "bartowski", "SmolLM2-135M-Instruct-GGUF", ["SmolLM2-135M-Instruct-Q8_0.gguf"], null).Path;

    private const string Prompt = "The history of the Roman Empire begins with the founding of the city of Rome in the eighth century BC, "
        + "when a small settlement on the banks of the Tiber grew into a kingdom, then a republic governed by elected magistrates and a senate, "
        + "and finally, after a century of civil wars, into an empire under Augustus whose institutions lasted for";

    /// <summary>Prefill the prompt, then teacher-force <paramref name="steps"/> decode tokens; returns one log-softmax row per step.</summary>
    private static float[][] Run(TransformerModel model, DotLLM.Core.Models.ModelConfig config, int[] tokens, int prefill, int steps, IKvCache cache)
    {
        int vocab = config.VocabSize;
        int[] positions = new int[prefill];
        for (int i = 0; i < prefill; i++) positions[i] = i;
        using (model.Forward(tokens.AsSpan(0, prefill), positions, -1, cache, lastTokenLogitsOnly: true)) { }
        var rows = new float[steps][];
        for (int s = 0; s < steps; s++)
        {
            int p = prefill + s;
            using var t = model.Forward(tokens.AsSpan(p, 1), new[] { p }, -1, cache, lastTokenLogitsOnly: true);
            float* row = (float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab;
            var lp = new float[vocab];
            float mx = float.NegativeInfinity;
            for (int v = 0; v < vocab; v++) mx = MathF.Max(mx, row[v]);
            double sum = 0;
            for (int v = 0; v < vocab; v++) sum += Math.Exp(row[v] - mx);
            float lse = mx + (float)Math.Log(sum);
            for (int v = 0; v < vocab; v++) lp[v] = row[v] - lse;
            rows[s] = lp;
        }
        return rows;
    }

    private static (double MaxKl, int Top1Agree) Compare(float[][] reference, float[][] arm)
    {
        double maxKl = 0; int agree = 0;
        for (int s = 0; s < reference.Length; s++)
        {
            double kl = 0; int ap = 0, aq = 0;
            var p = reference[s]; var q = arm[s];
            for (int v = 0; v < p.Length; v++)
            {
                kl += Math.Exp(p[v]) * ((double)p[v] - q[v]);
                if (p[v] > p[ap]) ap = v;
                if (q[v] > q[aq]) aq = v;
            }
            maxKl = Math.Max(maxKl, kl);
            if (ap == aq) agree++;
        }
        return (maxKl, agree);
    }

    [SkippableFact]
    public void DenseModel_F16AndQ8_0Caches_TrackTheF32Cache_AndEngagedTheNarrowPath()
    {
        string path = FindSmolLm() ?? "";
        Skip.If(!File.Exists(path), "SmolLM-135M GGUF not cached (dotllm model pull QuantFactory/SmolLM-135M-GGUF)");

        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var tokenizer = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        int[] tokens = tokenizer.Encode(Prompt);
        const int steps = 12;
        Skip.If(tokens.Length < 40 + steps, $"prompt tokenised to only {tokens.Length} tokens");
        int prefill = tokens.Length - steps;

        using var model = TransformerModel.LoadFromGguf(gguf, config);
        Assert.True(model.SupportsF16KvCache);
        var geom = KvGeometry.FromConfig(config, model.SupportsCompactSlidingKv);
        int capacity = tokens.Length + 8;

        // Engine default: F16 rows for this model; q8_0 opt-in is the window-less quantized cache.
        using (var def = CpuKvDefaults.Create(model, geom, capacity, CpuKvMode.F16))
            Assert.Equal(DType.Float16, Assert.IsType<SimpleKvCache>(def).ElementType);

        bool saved = Attention.KvInt8QkEnabled;
        try
        {
            Attention.KvInt8QkEnabled = true;
            float[][] f32, f16, q8, q8f32dot;
            using (var c = new SimpleKvCache(geom, capacity, DType.Float32)) f32 = Run(model, config, tokens, prefill, steps, c);
            using (var c = new SimpleKvCache(geom, capacity, DType.Float16)) f16 = Run(model, config, tokens, prefill, steps, c);
            using (var c = CpuKvDefaults.Create(model, geom, capacity, CpuKvMode.Q8_0)) q8 = Run(model, config, tokens, prefill, steps, c);
            Attention.KvInt8QkEnabled = false;
            using (var c = CpuKvDefaults.Create(model, geom, capacity, CpuKvMode.Q8_0)) q8f32dot = Run(model, config, tokens, prefill, steps, c);

            var (klF16, agreeF16) = Compare(f32, f16);
            var (klQ8, agreeQ8) = Compare(f32, q8);
            var (klQ8Ref, agreeQ8Ref) = Compare(f32, q8f32dot);
            var (klInt8VsF32Dot, _) = Compare(q8f32dot, q8);
            _out.WriteLine($"{Path.GetFileName(path)}: {tokens.Length} tokens, {steps} decode rows. max KL vs F32 KV: f16 {klF16:E2} (top-1 {agreeF16}/{steps}), "
                + $"q8_0+int8 {klQ8:E2} ({agreeQ8}/{steps}), q8_0 F32-dot {klQ8Ref:E2} ({agreeQ8Ref}/{steps}); int8 vs F32-dot {klInt8VsF32Dot:E2}");

            // Storage-format error on a 135M model at 1e-3..1e-2 KL is the E5 class; a wrong head offset, block count or
            // a format misread lands at 1e-1..1e+1 (see the F16-as-F32 negative control in KvInt8QkAttentionTests).
            Assert.True(klF16 < 2e-2, $"F16 KV max KL {klF16:E2} is outside the storage-format class");
            Assert.True(klQ8 < 5e-2, $"Q8_0 + int8 QK^T max KL {klQ8:E2} is outside the storage-format class");
            Assert.True(klQ8Ref < 5e-2, $"Q8_0 F32-dot max KL {klQ8Ref:E2} is outside the storage-format class");
            Assert.True(agreeF16 >= steps - 1 && agreeQ8 >= steps - 2, "top-1 agreement collapsed");

            // The narrow paths ran: F16 rows and quantised Q both change the logits at the ULP level or above.
            Assert.True(klF16 > 0, "F16 cache produced bit-identical logits to the F32 cache: the model read F32 rows");
            Assert.True(klInt8VsF32Dot > 0, "int8 QK^T produced bit-identical logits to the F32-dequant dot: the int8 path did not run");
        }
        finally
        {
            Attention.KvInt8QkEnabled = saved;
        }
    }
}
