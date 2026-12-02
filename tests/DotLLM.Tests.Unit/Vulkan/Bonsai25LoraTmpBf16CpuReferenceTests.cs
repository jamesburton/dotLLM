using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2110: backend-independent measurement of what BF16 rounding of the LoRA stage-1 <c>tmp</c> does to the logits. The CPU model computes the delta with a scalar
/// reference whose <c>tmp</c> is either kept F32 (control) or rounded to BF16 (RNE) exactly like the GPU kernels; everything else is identical, so the KL is the
/// effect of the rounding alone on the real checkpoint and adapter (text prompt, teacher-forced, 5 stages), with no GPU involved.
/// </summary>
[Trait("Category", "RealModel")]
public sealed class Bonsai25LoraTmpBf16CpuReferenceTests
{
    private readonly ITestOutputHelper _out;
    public Bonsai25LoraTmpBf16CpuReferenceTests(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public void Cpu_Bf16RoundedTmp_VsF32Tmp_OnTheRealAdapter()
    {
        var fx = new Bonsai25ImageLoraTests.Fixture();
        Skip.If(fx.Path is null || fx.AdapterPath is null, "checkpoint or adapter not found");
        using var gguf = GgufFile.Open(fx.Path!);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        fx.Vocab = config.VocabSize;
        var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        fx.Text = tok.Encode("<|im_start|>user\n<|vision_start|>").Concat(tok.Encode("<|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n")).ToArray();
        using var adapter = GgufLoraAdapterLoader.Load("bonsai25-uncensored", fx.AdapterPath!, config);
        using var cpu = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        IKvCache Kv() => new SimpleKvCache(cpu.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 256);

        Bonsai25ImageLoraTests.Run Go(int emu, int[]? forced)
        {
            cpu.LoraTmpEmulation = emu;
            try { using var kv = Kv(); return fx.DriveText(cpu, kv, adapter, forced, cpu.ResetSequenceState); }
            finally { cpu.LoraTmpEmulation = 0; }
        }
        var normal = Go(0, null);
        var control = Go(1, normal.Greedy);
        var bf = Go(2, normal.Greedy);
        double Max(Bonsai25ImageLoraTests.Run a, Bonsai25ImageLoraTests.Run b) => Enumerable.Range(0, a.Logits.Length).Max(s => Bonsai25ImageLoraTests.Kl(a.Logits[s], b.Logits[s]));
        double MaxAbs(Bonsai25ImageLoraTests.Run a, Bonsai25ImageLoraTests.Run b) => a.Logits.Select((l, s) => l.Zip(b.Logits[s], (p, q) => Math.Abs(p - q)).Max()).Max();
        string Per(Bonsai25ImageLoraTests.Run a, Bonsai25ImageLoraTests.Run b) => string.Join(" ", Enumerable.Range(0, a.Logits.Length).Select(s => Bonsai25ImageLoraTests.Kl(a.Logits[s], b.Logits[s]).ToString("E1")));
        _out.WriteLine($"control (scalar F32 tmp) vs the normal CPU kernel: max KL {Max(normal, control):E2}, max|dlogit| {MaxAbs(normal, control):E2}");
        _out.WriteLine($"BF16-rounded tmp vs F32 tmp (CPU): max KL {Max(control, bf):E2}, max|dlogit| {MaxAbs(control, bf):E2}; per stage {Per(control, bf)}");
        // No numeric bound: the data is the point. Measured 2026-12-02 (Strix CPU): scalar F32 tmp vs the normal CPU kernel (summation order only) max KL 1.9e-4 / max|dlogit| 0.22;
        // BF16-rounded tmp vs scalar F32 tmp max KL 3.4e-4 / 0.30, per stage 3.4e-4 1.6e-4 2.6e-6 3.0e-8 8.3e-5. Only the sanity that the rounding changes something is asserted.
        Assert.True(Max(control, bf) > 0, "BF16 rounding of tmp must change the logits (control for the emulation)");
    }
}
