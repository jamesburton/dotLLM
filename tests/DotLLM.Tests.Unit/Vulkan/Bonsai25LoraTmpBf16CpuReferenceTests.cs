using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2110: how much does the stage-0 logit distribution (the final prefill row of the text prompt, the most sensitive stage) move with nothing but the F32 reduction order
/// of the LoRA stage-1 <c>tmp</c>, and with BF16 rounding of it? CPU only, real checkpoint, real AtomicChat adapter. The CPU model computes the delta with a scalar
/// reference whose <c>tmp</c> reduction is one of: sequential, reverse, the CUDA fused kernel's order (strided FMA partials, warp shuffle tree) at block 32 / 64 / 128 / 256,
/// exact (double), or sequential then rounded to BF16; everything else is identical. The spread of KL across the valid F32 orders is the order-noise floor against which a
/// CUDA-vs-CPU parity bound at this stage is judged.
/// </summary>
[Trait("Category", "RealModel")]
public sealed class Bonsai25LoraTmpBf16CpuReferenceTests
{
    private readonly ITestOutputHelper _out;
    public Bonsai25LoraTmpBf16CpuReferenceTests(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public unsafe void Cpu_Stage0_OrderNoiseFloor_AndBf16Rounding_OnTheRealAdapter()
    {
        var fx = new Bonsai25ImageLoraTests.Fixture();
        Skip.If(fx.Path is null || fx.AdapterPath is null, "checkpoint or adapter not found");
        using var gguf = GgufFile.Open(fx.Path!);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        int[] text = tok.Encode("<|im_start|>user\n<|vision_start|>").Concat(tok.Encode("<|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n")).ToArray();
        using var adapter = GgufLoraAdapterLoader.Load("bonsai25-uncensored", fx.AdapterPath!, config);
        using var cpu = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        int[] pos = Enumerable.Range(0, text.Length).ToArray();

        float[] Stage0(ILoraAdapter? a, int mode, int block = 128)
        {
            cpu.LoraTmpEmulation = mode; cpu.LoraTmpEmuBlock = block; cpu.LoraTmpEmuStats.Clear();
            try
            {
                using var kv = new SimpleKvCache(cpu.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 256);
                cpu.ResetSequenceState();
                using var t = a is null ? cpu.Forward(text, pos, -1, kv) : cpu.Forward(text, pos, -1, kv, a);
                var row = new float[config.VocabSize];
                new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * config.VocabSize, config.VocabSize).CopyTo(row);
                return row;
            }
            finally { cpu.LoraTmpEmulation = 0; }
        }

        var normal = Stage0(adapter, 0);
        var off = Stage0(null, 0);
        _out.WriteLine($"adapter effect at stage 0 (CPU normal kernel, KL(no adapter || adapter)): {Bonsai25ImageLoraTests.Kl(off, normal):E2}");
        var variants = new (string Name, int Mode, int Block)[]
        {
            ("seq F32", 1, 128), ("reverse F32", 5, 128), ("cuda-order b128 (fma)", 3, 128), ("cuda-order b128 (no fma)", 6, 128),
            ("cuda-order b64", 3, 64), ("cuda-order b256", 3, 256), ("cuda-order b32", 3, 32), ("exact (double)", 4, 128), ("seq F32 + BF16 tmp", 2, 128),
        };
        var rows = new Dictionary<string, float[]>();
        foreach (var (name, mode, block) in variants)
        {
            rows[name] = Stage0(adapter, mode, block);
            if (mode is 1 or 3)
            {
                // The cancellation story: relative error of this order's F32 tmp against the exact double sum, per projection, and mean |sum| / sum|terms| (1 = no cancellation).
                foreach (var (proj, st) in cpu.LoraTmpEmuStats.OrderBy(e => e.Key))
                    _out.WriteLine($"  [{name}] {proj,-12} n={st.N,4}: tmp rel.err vs exact max {st.MaxRel:E1} mean {st.SumRel / st.N:E1}; mean |sum|/sum|terms| {st.SumCancel / st.N:E2}");
            }
        }
        var exact = rows["exact (double)"];
        _out.WriteLine("variant | KL(normal CPU kernel || v) | KL(exact || v)");
        foreach (var (name, _, _) in variants)
            _out.WriteLine($"{name,-26} | {Bonsai25ImageLoraTests.Kl(normal, rows[name]):E2} | {Bonsai25ImageLoraTests.Kl(exact, rows[name]):E2}");
        double fmin = double.MaxValue, fmax = 0;
        var f32Names = variants.Where(v => v.Mode is 1 or 3 or 5 or 6 or 4).Select(v => v.Name).ToArray();
        foreach (var a in f32Names.Append("normal CPU kernel"))
            foreach (var b in f32Names.Append("normal CPU kernel"))
            {
                if (string.CompareOrdinal(a, b) >= 0) continue;
                var ra = a == "normal CPU kernel" ? normal : rows[a]; var rb = b == "normal CPU kernel" ? normal : rows[b];
                double k = Bonsai25ImageLoraTests.Kl(ra, rb);
                fmin = Math.Min(fmin, k); fmax = Math.Max(fmax, k);
            }
        _out.WriteLine($"pairwise KL across the valid F32 reductions (incl. the normal CPU kernel and exact): min {fmin:E2}, max {fmax:E2}");
        Assert.True(fmax > 0, "the reduction orders must differ (control for the emulation)");
    }
}
