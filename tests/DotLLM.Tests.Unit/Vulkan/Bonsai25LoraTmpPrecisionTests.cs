using System.Diagnostics;
using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2110 evaluation: is storing the LoRA stage-1 intermediate <c>tmp[rows, rank] = x.B</c> as BF16 (widened on read, F32 accumulate) lossless against F32 tmp?
/// Vulkan with Vulkan (the same kernels except the tmp storage), real Bonsai 2.5 PQ2_0 checkpoint, image and text prompts, teacher-forced over the F32 run's
/// greedy tokens, for the real rank-1 AtomicChat adapter and all-site synthetic adapters of rank 16 and 32 (long x.B sums: in = 5120 / 17408). Reports KL and
/// max |dlogit| of BF16-tmp vs F32-tmp, against the adapter's own effect (KL off vs on) so the loss is read on a scale, and times decode with each.
/// </summary>
[Trait("Category", "GPU")]
[Trait("Category", "RealModel")]
[Collection("VulkanKernels")]
public sealed class Bonsai25LoraTmpPrecisionTests : IClassFixture<Bonsai25ImageLoraTests.Fixture>
{
    private readonly Bonsai25ImageLoraTests.Fixture _fx;
    private readonly ITestOutputHelper _out;

    public Bonsai25LoraTmpPrecisionTests(Bonsai25ImageLoraTests.Fixture fx, ITestOutputHelper output) { _fx = fx; _out = output; }

    private static double MaxAbs(Bonsai25ImageLoraTests.Run a, Bonsai25ImageLoraTests.Run b)
    {
        double m = 0;
        for (int s = 0; s < a.Logits.Length; s++)
            for (int i = 0; i < a.Logits[s].Length; i++) m = Math.Max(m, Math.Abs(a.Logits[s][i] - b.Logits[s][i]));
        return m;
    }

    private static double MaxKl(Bonsai25ImageLoraTests.Run a, Bonsai25ImageLoraTests.Run b)
        => Enumerable.Range(0, a.Logits.Length).Max(s => Bonsai25ImageLoraTests.Kl(a.Logits[s], b.Logits[s]));

    [SkippableFact]
    public void Vulkan_Bf16Tmp_VsF32Tmp_KlAndLogitDelta()
    {
        _fx.EnsureVulkanOnly(_out);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        var failures = new List<string>();
        try
        {
            foreach (var (name, adapter) in new (string, ILoraAdapter)[] { ("AtomicChat r1", _fx.Adapter!), ("synthetic r16", _fx.Synth16!), ("synthetic r32", _fx.Synth32!) })
            {
                foreach (bool image in new[] { true, false })
                {
                    Bonsai25ImageLoraTests.Run Drive(ILoraAdapter? a, bool bf16, int[]? forced)
                    {
                        vk.LoraTmpBf16Override = bf16;
                        using var kv = vk.CreateKvCache(256);
                        return image ? _fx.Drive(vk, kv, spans, a, forced, vk.ResetSequenceState) : _fx.DriveText(vk, kv, a, forced, vk.ResetSequenceState);
                    }
                    var f32 = Drive(adapter, bf16: false, null);
                    var bf = Drive(adapter, bf16: true, f32.Greedy);
                    var f32Again = Drive(adapter, bf16: false, f32.Greedy);   // run-to-run noise floor of the same arm
                    var off = Drive(null, bf16: false, f32.Greedy);
                    double klBf = MaxKl(f32, bf), absBf = MaxAbs(f32, bf), klNoise = MaxKl(f32, f32Again), effect = MaxKl(off, f32);
                    int agree = Enumerable.Range(0, f32.Logits.Length).Count(s => Bonsai25ImageLoraTests.Argmax(f32.Logits[s]) == Bonsai25ImageLoraTests.Argmax(bf.Logits[s]));
                    _out.WriteLine($"{name} {(image ? "image" : "text ")}: BF16-tmp vs F32-tmp max KL {klBf:E2}, max|dlogit| {absBf:E2}, argmax agree {agree}/{f32.Logits.Length}; per-stage KL {string.Join(" ", Enumerable.Range(0, f32.Logits.Length).Select(s => Bonsai25ImageLoraTests.Kl(f32.Logits[s], bf.Logits[s]).ToString("E1")))}; F32 rerun noise KL {klNoise:E2}; adapter effect KL(off||on) {effect:E2}");
                    if (klBf >= 3e-3) failures.Add($"{name} {(image ? "image" : "text")}: KL {klBf:E2}");
                    Assert.True(effect > 100 * Math.Max(klNoise, 1e-12) || effect > 1e-4, $"{name}: the adapter must visibly act (control)");
                }
            }
        }
        finally { vk.LoraTmpBf16Override = null; }
        Assert.Empty(failures);
    }

    [SkippableFact]
    public void Vulkan_Bf16Tmp_DecodeTime_VsF32Tmp()
    {
        _fx.EnsureVulkanOnly(_out);
        var vk = _fx.Vk!;
        const int steps = 40;
        double Time(ILoraAdapter a, bool bf16)
        {
            vk.LoraTmpBf16Override = bf16;
            using var kv = vk.CreateKvCache(256);
            vk.ResetSequenceState();
            var pos = Enumerable.Range(0, _fx.Text.Length).ToArray();
            using (var t = vk.Forward(_fx.Text, pos, -1, kv, a)) { }
            for (int s = 0; s < 3; s++) { using var w = vk.Forward([198], [_fx.Text.Length + s], -1, kv, a); }   // warm the decode path
            var sw = Stopwatch.StartNew();
            for (int s = 3; s < steps; s++) { using var step = vk.Forward([198], [_fx.Text.Length + s], -1, kv, a); }
            return sw.Elapsed.TotalMilliseconds / (steps - 3);
        }
        try
        {
            foreach (var (name, adapter) in new (string, ILoraAdapter)[] { ("AtomicChat r1", _fx.Adapter!), ("synthetic r32", _fx.Synth32!) })
            {
                Time(adapter, false); Time(adapter, true);   // untimed warm-up of both pipelines
                var f = new List<double>(); var b = new List<double>();
                for (int rep = 0; rep < 4; rep++) { f.Add(Time(adapter, false)); b.Add(Time(adapter, true)); }   // alternated
                _out.WriteLine($"{name}: decode ms/token F32-tmp {string.Join(" ", f.Select(x => x.ToString("F1")))} (median {f.OrderBy(x => x).ElementAt(2):F1}); BF16-tmp {string.Join(" ", b.Select(x => x.ToString("F1")))} (median {b.OrderBy(x => x).ElementAt(2):F1})");
            }
        }
        finally { vk.LoraTmpBf16Override = null; }
    }
}
