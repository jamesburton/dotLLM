using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>Diagnostic probe (#2143): where does the CPU-vs-Vulkan base gap on the LoRA fixture come from. Opt-in (DOTLLM_INK_LORA_PROBE=1).</summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class Inkling2VulkanLoraProbeTests
{
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private readonly ITestOutputHelper _o;
    public Inkling2VulkanLoraProbeTests(ITestOutputHelper o) => _o = o;

    private sealed class Run
    {
        public readonly List<(string Name, float[] Data)> Traces = [];
        public readonly Dictionary<int, List<int>> Sel = new();
        public readonly Dictionary<int, float[]> Scores = new();
        public float[] Logits = [];
    }

    [SkippableTheory]
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("bf16")]
    public void GridProbe(string act)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_INK_LORA_PROBE") == "1", "probe only");
        Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan");
        using var dev = VulkanDevice.Create();
        var opt = act switch { "f32" => new Inkling2VulkanOptions(ActivationF32: true), "f16" => new Inkling2VulkanOptions(), _ => new Inkling2VulkanOptions(ActivationF16: false) };
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        (float[] L, Dictionary<int, List<int>> S) Go(Inkling2LoraFixture fx, ILoraAdapter? a)
        {
            using var f = GgufFile.Open(fx.WriteGguf(q8: true));
            using var vk = VulkanInkling2TransformerModel.BuildFromGguf(dev, f, GgufModelConfigExtractor.Extract(f.Metadata), Inkling2VulkanTests.SpvDir(), opt);
            var sel = new Dictionary<int, List<int>>();
            vk.RouteTrace = (slot, s) => { if (!sel.TryGetValue(slot, out var l)) sel[slot] = l = []; l.AddRange(s); };
            using var t = ((IModel)vk).Forward(Prompt, pos, -1, null, a);
            return (new ReadOnlySpan<float>((void*)t.DataPointer, Prompt.Length * t.Shape[1]).ToArray(), sel);
        }
        static float MaxAbs(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }
        using var fx = new Inkling2LoraFixture(grid: true);
        var b0 = Go(fx, null);
        foreach (var g in new[] { "q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", "mlp.gate", "gate_proj", "up_proj", "down_proj", "controllers", "all" })
        {
            var sites = Inkling2LoraFixture.AllSites().Where(s => g == "all" || s.Proj == g || (g.EndsWith("_proj") && s.Proj.StartsWith("mlp.experts.") && s.Proj.EndsWith(g)) || (g == "controllers" && s.Proj.StartsWith("controllers."))).ToList();
            foreach (int rank in g == "all" ? new[] { 5, 70 } : new[] { 5 })
            {
                using var ad = fx.BuildGridAdapter(g, sites, rank);
                using var mfx = new Inkling2LoraFixture(grid: true);
                mfx.Merge(ad); mfx.AssertMergedIsExact();
                var m = Go(mfx, null); var h = Go(fx, ad);
                bool same = m.S.Keys.All(k => h.S.TryGetValue(k, out var l) && Enumerable.Range(0, Prompt.Length).All(t => m.S[k].GetRange(t * 2, 2).OrderBy(x => x).SequenceEqual(l.GetRange(t * 2, 2).OrderBy(x => x))));
                float eff = MaxAbs(m.L, b0.L), err = MaxAbs(m.L, h.L);
                _o.WriteLine($"{act} {g} r{rank}: effect {eff:G4}, hook-vs-merged {err:G3} ({err / eff:P2}), selections same {same}, base-vs-merged sel same {m.S.Keys.All(k => b0.S[k].SequenceEqual(m.S[k]))}");
            }
        }
    }

    [SkippableTheory]
    [InlineData(false, "f32")]
    [InlineData(true, "f32")]
    [InlineData(true, "f16")]
    [InlineData(true, "bf16")]
    public void Probe(bool q8ExactCpu, string act)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_INK_LORA_PROBE") == "1", "probe only");
        Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan");
        using var fx = new Inkling2LoraFixture(q8Exact: q8ExactCpu);
        using var cpuFile = GgufFile.Open(fx.WriteGguf(q8: !q8ExactCpu));
        using var vkFile = GgufFile.Open(fx.WriteGguf(q8: true));
        var cfg = GgufModelConfigExtractor.Extract(vkFile.Metadata);
        using var cpu = Inkling2TransformerModel.LoadFromGguf(cpuFile, GgufModelConfigExtractor.Extract(cpuFile.Metadata), ThreadingConfig.SingleThreaded, new Inkling2Options(ConvState: Inkling2ConvStateStorage.BF16));
        using var dev = VulkanDevice.Create();
        var opt = act switch { "f32" => new Inkling2VulkanOptions(ActivationF32: true), "f16" => new Inkling2VulkanOptions(), _ => new Inkling2VulkanOptions(ActivationF16: false) };
        using var vk = VulkanInkling2TransformerModel.BuildFromGguf(dev, vkFile, cfg, Inkling2VulkanTests.SpvDir(), opt);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();

        Run RunCpu(ILoraAdapter? a)
        {
            var r = new Run();
            cpu.Trace = (n, d, _, _) => r.Traces.Add((n, d.ToArray()));
            cpu.RouteTrace = (slot, sel, sc) => { r.Sel[slot] = sel.ToList(); r.Scores[slot] = sc; };
            using var st = cpu.CreateState();
            using var t = cpu.ForwardWithState(Prompt, pos, -1, st, false, a);
            r.Logits = new ReadOnlySpan<float>((void*)t.DataPointer, Prompt.Length * t.Shape[1]).ToArray();
            cpu.Trace = null; cpu.RouteTrace = null;
            return r;
        }
        Run RunVk(ILoraAdapter? a)
        {
            var r = new Run();
            vk.Trace = (n, d, _, _) => r.Traces.Add((n, d));
            vk.RouteTrace = (slot, sel) => { if (!r.Sel.TryGetValue(slot, out var l)) r.Sel[slot] = l = []; l.AddRange(sel); };
            vk.ResetSequenceState();
            using var t = ((IModel)vk).Forward(Prompt, pos, -1, null, a);
            r.Logits = new ReadOnlySpan<float>((void*)t.DataPointer, Prompt.Length * t.Shape[1]).ToArray();
            vk.Trace = null; vk.RouteTrace = null;
            return r;
        }
        static float MaxAbs(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

        void Compare(string tag, Run c, Run v)
        {
            foreach (var (n, d) in v.Traces)
            {
                var hit = c.Traces.FirstOrDefault(x => x.Name == n);
                if (hit.Data is null) continue;
                double num = 0, den = 0;
                for (int i = 0; i < d.Length; i++) { double e = hit.Data[i] - d[i]; num += e * e; den += (double)hit.Data[i] * hit.Data[i]; }
                _o.WriteLine($"  {tag} trace {n}: relL2 {Math.Sqrt(num / den):E2} maxabs {MaxAbs(hit.Data, d):E2}");
            }
            int K = 2, E = 4, flips = 0; float minMargin = float.MaxValue, minFlipMargin = float.MaxValue;
            foreach (var (slot, cs) in c.Sel.OrderBy(k => k.Key))
            {
                if (!v.Sel.TryGetValue(slot, out var vs)) { _o.WriteLine($"  {tag} slot {slot}: no vulkan selection"); continue; }
                for (int t = 0; t < Prompt.Length; t++)
                {
                    var sc = c.Scores[slot].AsSpan(t * E, E).ToArray().OrderByDescending(x => x).ToArray();
                    float margin = sc[K - 1] - sc[K];
                    minMargin = Math.Min(minMargin, margin);
                    var a = cs.GetRange(t * K, K).OrderBy(x => x); var b = vs.GetRange(t * K, K).OrderBy(x => x);
                    if (!a.SequenceEqual(b)) { flips++; minFlipMargin = Math.Min(minFlipMargin, margin); _o.WriteLine($"  {tag} FLIP slot {slot} tok {t}: cpu [{string.Join(',', a)}] vk [{string.Join(',', b)}] cpu margin {margin:E2}"); }
                }
            }
            _o.WriteLine($"  {tag}: logits maxabs gap {MaxAbs(c.Logits, v.Logits):G4} (logit scale {c.Logits.Max(Math.Abs):G4}), flips {flips}, min cpu margin {minMargin:E2}");
        }

        _o.WriteLine($"=== q8ExactCpu={q8ExactCpu} act={act}");
        var cb = RunCpu(null); var vb = RunVk(null);
        Compare("base", cb, vb);
        foreach (var (name, sites) in new (string, IEnumerable<(int, string)>)[]
        {
            ("q_proj", Inkling2LoraFixture.AllSites().Where(s => s.Proj == "q_proj")),
            ("mlp.gate", Inkling2LoraFixture.AllSites().Where(s => s.Proj == "mlp.gate")),
            ("experts.down", Inkling2LoraFixture.AllSites().Where(s => s.Proj.EndsWith("down_proj", StringComparison.Ordinal))),
            ("controllers", Inkling2LoraFixture.AllSites().Where(s => s.Proj.StartsWith("controllers.", StringComparison.Ordinal))),
            ("all", Inkling2LoraFixture.AllSites()),
        })
        {
            using var ad = Inkling2LoraFixture.BuildAdapter(name, sites, 5, 7f);
            var ca = RunCpu(ad); var va = RunVk(ad);
            Compare(name, ca, va);
            var dc = ca.Logits.Zip(cb.Logits, (x, y) => x - y).ToArray(); var dv = va.Logits.Zip(vb.Logits, (x, y) => x - y).ToArray();
            float eff = dc.Max(Math.Abs), err = MaxAbs(dc, dv);
            _o.WriteLine($"  {name}: CPU delta {eff:G4}, delta mismatch {err:G3} ({err / eff:P1})");
        }
    }
}
