using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Inkling 2 model (#2143) against the CPU reference running the same adapter on the same Q8_0 synthetic GGUF (<see cref="Inkling2LoraFixture"/>, hidden 64, head 128 x 3:1,
/// 16 relative lanes, 4 taps: the geometry the Vulkan kernels are written for). The comparison is of the adapter's EFFECT, <c>delta = adapted - base</c>, on each side: the quantized base weights and the
/// activation rounding are common to both, so the delta isolates the LoRA path (every site, the indexed expert kernels, the router variant, the controllers, chunking). Arms: F32 activations (tight: only
/// accumulation order differs), the default F16 activations and BF16 (looser: the stored activations round). Ranks 5, 40 and 70 prove there is no rank cap. Mutants (skipped site, wrong layer, first pass only,
/// gate / up swap, image drop) must each move the output well past the parity bound.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class Inkling2VulkanLoraTests : IDisposable
{
    private const float Alpha = 7f;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;

    public Inkling2VulkanLoraTests(ITestOutputHelper output) => _output = output;

    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); _dev?.Dispose(); }

    private static void SkipUnlessGpu()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    private sealed record Rig(Inkling2TransformerModel Cpu, VulkanInkling2TransformerModel Vk);

    private Rig Build(Inkling2VulkanOptions opt)
    {
        SkipUnlessGpu();
        var fx = new Inkling2LoraFixture();
        _owned.Add(fx);
        var file = GgufFile.Open(fx.WriteGguf(q8: true));
        _owned.Add(file);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var cpu = Inkling2TransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.SingleThreaded, new Inkling2Options(ConvState: Inkling2ConvStateStorage.BF16));
        _owned.Add(cpu);
        _dev ??= VulkanDevice.Create();
        var vk = VulkanInkling2TransformerModel.BuildFromGguf(_dev, file, cfg, Inkling2VulkanTests.SpvDir(), opt);
        _owned.Add(vk);
        return new Rig(cpu, vk);
    }

    private static Inkling2VulkanOptions F32Act(int chunk = 128) => new(ActivationF32: true, MaxChunk: chunk);
    private static Inkling2VulkanOptions F16Act(int chunk = 128) => new(MaxChunk: chunk);
    private static Inkling2VulkanOptions Bf16Act(int chunk = 128) => new(ActivationF16: false, MaxChunk: chunk);

    private static float[] CpuRun(Inkling2TransformerModel m, ILoraAdapter? adapter, IReadOnlyList<ImageSpan>? images = null)
    {
        using var st = m.CreateState();
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        using var r = images is null ? m.ForwardWithState(Prompt, pos, -1, st, false, adapter) : m.ForwardWithImagesAndState(Prompt, pos, -1, st, images, false, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
    }

    private static float[] VkRun(VulkanInkling2TransformerModel m, ILoraAdapter? adapter, IReadOnlyList<ImageSpan>? images = null)
    {
        m.ResetSequenceState();
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        using var r = images is null ? ((IModel)m).Forward(Prompt, pos, -1, null, adapter) : m.ForwardWithImages(Prompt, pos, -1, images, null, false, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
    }

    private static float MaxAbs(float[] a) { float m = 0; foreach (float v in a) m = Math.Max(m, Math.Abs(v)); return m; }

    private static float[] Sub(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        var d = new float[a.Length];
        for (int i = 0; i < d.Length; i++) { d[i] = a[i] - b[i]; Assert.True(float.IsFinite(d[i]), $"non-finite at {i}"); }
        return d;
    }

    // Bound on the difference of the two deltas as a fraction of the CPU delta's size: the F32-activation arm differs only in accumulation order, F16 / BF16 round every stored activation.
    private const float TightFrac = 0.02f, F16Frac = 0.12f, Bf16Frac = 0.3f, MinEffect = 0.05f;

    private static IEnumerable<(int, string)> SitesOfGroup(string g) => Inkling2LoraFixture.AllSites().Where(s =>
        g.StartsWith("experts:", StringComparison.Ordinal) ? s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && s.Proj.EndsWith(g["experts:".Length..], StringComparison.Ordinal)
        : g.StartsWith("controllers:", StringComparison.Ordinal) ? s.Proj.StartsWith("controllers." + g["controllers:".Length..] + ".", StringComparison.Ordinal)
        : s.Proj == g);

    public static IEnumerable<object[]> Groups() => new[] { "q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", "mlp.gate",
        "experts:gate_proj", "experts:up_proj", "experts:down_proj", "controllers:attn", "controllers:k", "controllers:v", "controllers:mlp" }.Select(g => new object[] { g });

    private float Compare(Rig rig, ILoraAdapter adapter, float frac, string what, IReadOnlyList<ImageSpan>? images = null)
    {
        float[] cb = CpuRun(rig.Cpu, null, images), ca = CpuRun(rig.Cpu, adapter, images);
        float[] vb = VkRun(rig.Vk, null, images), va = VkRun(rig.Vk, adapter, images);
        float[] dCpu = Sub(ca, cb), dVk = Sub(va, vb);
        float effect = MaxAbs(dCpu), floor = MaxAbs(Sub(vb, cb)), err = MaxAbs(Sub(dVk, dCpu));
        _output.WriteLine($"{what}: CPU delta {effect:G4}, Vulkan delta {MaxAbs(dVk):G4}, delta mismatch {err:G3} ({err / effect:P1}), base parity floor {floor:G3}");
        Assert.True(effect > MinEffect, $"{what}: the adapter must move the CPU logits (effect {effect})");
        Assert.True(MaxAbs(dVk) > 0.5f * effect, $"{what}: the Vulkan model barely applied the adapter (delta {MaxAbs(dVk)} vs CPU {effect})");
        Assert.True(err <= frac * effect, $"{what}: the Vulkan adapter delta differs from the CPU delta by {err} ({err / effect:P1} of {effect}); bound {frac:P0}");
        return effect;
    }

    [SkippableTheory]
    [MemberData(nameof(Groups))]
    public void F32Activations_SiteGroup_MatchesTheCpuDelta(string group)
    {
        var rig = Build(F32Act());
        using var adapter = Inkling2LoraFixture.BuildAdapter("g", SitesOfGroup(group), 5, Alpha);
        Compare(rig, adapter, TightFrac, group);
    }

    [SkippableTheory]
    [InlineData(5)]
    [InlineData(40)]   // above the 32-rank cap of the other Vulkan LoRA kernels
    [InlineData(70)]
    public void F16Activations_AllSites_AnyRank_MatchesTheCpuDelta(int rank)
    {
        var rig = Build(F16Act());
        using var adapter = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), rank, Alpha, amplitude: 0.1f);
        Compare(rig, adapter, F16Frac, $"F16 act, rank {rank}");
        Assert.True(rig.Vk.LoraDenseDispatches > 0 && rig.Vk.LoraExpertDispatches > 0, "the dense and the expert-indexed delta kernels must both have run");
    }

    [SkippableFact]
    public void Bf16Activations_AllSites_MatchesTheCpuDelta()
    {
        var rig = Build(Bf16Act());
        using var adapter = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), 5, Alpha);
        Compare(rig, adapter, Bf16Frac, "BF16 act");
    }

    [SkippableFact]
    public void F32Factors_AreTheControl_AndMatchTheF16Factors()
    {
        var rig = Build(F32Act());
        using var adapter = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), 5, Alpha);
        rig.Vk.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32;
        float[] f32 = VkRun(rig.Vk, adapter);
        rig.Vk.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.BF16;
        float[] bf = VkRun(rig.Vk, adapter);   // a new format needs a new upload: the adapter is the same instance, so force it by switching the cached adapter
        float[] baseVk = VkRun(rig.Vk, null);
        Assert.True(MaxAbs(Sub(f32, baseVk)) > MinEffect);
        Assert.True(MaxAbs(Sub(f32, bf)) < 0.1f * MaxAbs(Sub(f32, baseVk)) + 1e-3f);
    }

    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void Stage1Tmp_Bf16Default_AndF32OptOut_BothMatchTheCpuDelta(bool bf16)
    {
        var rig = Build(F32Act());
        rig.Vk.LoraTmpBf16Override = bf16;
        using var adapter = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), 40, Alpha, amplitude: 0.1f);
        // BF16 tmp rounds the rank-sized intermediate once (8 mantissa bits); F32 tmp is the control
        Compare(rig, adapter, bf16 ? 0.05f : TightFrac, bf16 ? "BF16 tmp" : "F32 tmp");
    }

    [SkippableFact]
    public void Chunked_Prefill_Matches_SingleChunk()
    {
        // MaxChunk 5 splits the 12-token prompt into chunks 5 + 5 + 2: a chunk-0-only bug, or a stale per-chunk delta buffer, shows against the single-chunk run.
        var rig = Build(F32Act(chunk: 5));
        var one = Build(F32Act(chunk: 128));
        using var adapter = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), 5, Alpha);
        float[] chunked = VkRun(rig.Vk, adapter), whole = VkRun(one.Vk, adapter);
        float effect = MaxAbs(Sub(whole, VkRun(one.Vk, null)));
        float err = MaxAbs(Sub(chunked, whole));
        _output.WriteLine($"chunked vs whole: err {err:G3}, effect {effect:G4}");
        Assert.True(effect > MinEffect);
        Assert.True(err < 0.02f * effect, $"chunked adapted prefill differs from the single-chunk one by {err}");
    }

    [SkippableFact]
    public void NullAdapter_AndZeroScale_AreIdenticalToTheBase()
    {
        var rig = Build(F16Act());
        float[] b = VkRun(rig.Vk, null);
        using var zero = Inkling2LoraFixture.BuildAdapter("zero", Inkling2LoraFixture.AllSites(), 5, alpha: 0f);
        float[] z = VkRun(rig.Vk, zero);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], z[i]);
        using var live = Inkling2LoraFixture.BuildAdapter("live", Inkling2LoraFixture.AllSites(), 5, Alpha);
        Assert.True(MaxAbs(Sub(VkRun(rig.Vk, live), b)) > MinEffect);
        float[] again = VkRun(rig.Vk, null);   // after an adapted forward the base is untouched
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], again[i]);
    }

    public static IEnumerable<object[]> Mutants() =>
    [
        ["SkipSite", "q_proj"], ["SkipSite", "k_proj"], ["SkipSite", "v_proj"], ["SkipSite", "o_proj"], ["SkipSite", "gate_attn"], ["SkipSite", "attn_sink_proj"], ["SkipSite", "rel_proj"],
        ["SkipSite", "k_conv_proj"], ["SkipSite", "v_conv_proj"], ["SkipSite", "mlp.gate"], ["SkipSite", "mlp.experts.*.gate_proj"], ["SkipSite", "mlp.experts.*.up_proj"],
        ["SkipSite", "mlp.experts.*.down_proj"], ["SkipSite", "controllers.*"],
        ["WrongLayer", null!], ["Pass0Only", null!], ["SwapGateUp", null!],
    ];

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_MovesTheOutput_SoTheParityTestsCanFail(string mutantName, string? site)
    {
        var rig = Build(F32Act());
        using var adapter = Inkling2LoraFixture.BuildAdapter("m", Inkling2LoraFixture.AllSites(), 5, Alpha);
        float[] good = VkRun(rig.Vk, adapter);
        float effect = MaxAbs(Sub(good, VkRun(rig.Vk, null)));
        rig.Vk.LoraMut = Enum.Parse<VulkanInkling2TransformerModel.LoraMutantVk>(mutantName);
        rig.Vk.LoraMutSite = site;
        float[] bad = VkRun(rig.Vk, adapter);
        rig.Vk.LoraMut = VulkanInkling2TransformerModel.LoraMutantVk.None;
        float moved = MaxAbs(Sub(bad, good));
        _output.WriteLine($"{mutantName} {site}: moves the logits by {moved:G4} (effect {effect:G4}, bound {TightFrac * effect:G3})");
        Assert.True(moved > 4 * TightFrac * effect, $"{mutantName} {site} survived: it moved the output by {moved}, below 4x the parity bound {TightFrac * effect}");
    }

    // ───────────────────────────── images, interface, admission ─────────────────────────────

    private ImageEmbeddings MakeImage(int tokens)
    {
        var emb = new ImageEmbeddings(tokens, 1, Inkling2LoraFixture.Hidden, "fixture");
        _owned.Add(emb);
        var rng = new Random(5);
        var rows = emb.Rows;
        for (int i = 0; i < rows.Length; i++) rows[i] = (Half)(((float)rng.NextDouble() * 2f - 1f) * 1.5f);
        return emb;
    }

    [SkippableFact]
    public void ImagePlusLora_AppliesToImageRows_MatchesTheCpuDelta_AndTheDropMutantDies()
    {
        var rig = Build(F32Act(chunk: 5));   // the image (positions 3..6) straddles the chunk boundary
        var emb = MakeImage(4);
        var spans = new[] { new ImageSpan(3, emb) };
        using var adapter = Inkling2LoraFixture.BuildAdapter("img", Inkling2LoraFixture.AllSites(), 5, Alpha);
        float effect = Compare(rig, adapter, TightFrac, "image + LoRA", spans);
        float[] good = VkRun(rig.Vk, adapter, spans);
        rig.Vk.LoraMut = VulkanInkling2TransformerModel.LoraMutantVk.DropOnImages;
        float[] dropped = VkRun(rig.Vk, adapter, spans);
        rig.Vk.LoraMut = VulkanInkling2TransformerModel.LoraMutantVk.None;
        Assert.True(MaxAbs(Sub(dropped, good)) > 4 * TightFrac * effect, "the image-path-drops-the-adapter mutant must change the output");
    }

    [SkippableFact]
    public void InterfaceSurface_CarriesTheAdapter_ForwardBatchAndMtpOverloads()
    {
        var rig = Build(F32Act());
        using var adapter = Inkling2LoraFixture.BuildAdapter("i", Inkling2LoraFixture.AllSites(), 5, Alpha);
        Assert.True(((IModel)rig.Vk).SupportsRuntimeLora);
        Assert.True(((IImageInputModel)rig.Vk).SupportsImageLora);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        float[] viaForward = VkRun(rig.Vk, adapter);
        float[] baseline = VkRun(rig.Vk, null);
        int vocab = viaForward.Length / Prompt.Length;

        rig.Vk.ResetSequenceState();
        using (var r = ((IModel)rig.Vk).Forward(Prompt, pos, -1, null, adapter, (IMtpState?)null))
            Assert.True(MaxAbs(Sub(new ReadOnlySpan<float>((void*)r.DataPointer, viaForward.Length).ToArray(), viaForward)) < 1e-6f);
        rig.Vk.ResetSequenceState();
        using (var r = ((IModel)rig.Vk).Forward(Prompt, pos, -1, null, adapter, (IMtpState?)null, true))
        {
            float[] last = new ReadOnlySpan<float>((void*)r.DataPointer, vocab).ToArray();
            Assert.True(MaxAbs(Sub(last, viaForward[^vocab..])) < 1e-6f);
        }
        rig.Vk.ResetSequenceState();
        var req = new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = null!, Adapter = adapter, LastTokenLogitsOnly = true };
        var outs = ((IModel)rig.Vk).ForwardBatch([req], -1);
        try
        {
            float[] last = new ReadOnlySpan<float>((void*)outs[0].DataPointer, vocab).ToArray();
            Assert.True(MaxAbs(Sub(last, baseline[^vocab..])) > MinEffect, "ForwardBatch silently dropped the adapter");
            Assert.True(MaxAbs(Sub(last, viaForward[^vocab..])) < 1e-6f);
        }
        finally { foreach (var t in outs) t.Dispose(); }
    }

    [SkippableFact]
    public void Admission_RefusesWhatCannotBeAppliedWhole_BeforeAnyState()
    {
        var rig = Build(F16Act());
        var m = rig.Vk;
        using var ok = Inkling2LoraFixture.BuildAdapter("ok", Inkling2LoraFixture.AllSites(), 5, Alpha);
        m.RequireAdapterAcceptable(ok);
        var bad = new LoraAdapter("bad", 5, Alpha, ["x"]);
        bad.AddLayerWeights(1, "attn_q_clip", new LoraLayerWeights(LoraAdapter.AllocAligned(Inkling2LoraFixture.HeadDim * 5), LoraAdapter.AllocAligned(5 * 4), 4, Inkling2LoraFixture.HeadDim));
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(bad));
        Assert.Contains("attn_q_clip", ex.Message);
        bad.Dispose();
        var wrong = new LoraAdapter("wrong", 5, Alpha, ["x"]);
        wrong.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned((long)Inkling2LoraFixture.QW * 5), LoraAdapter.AllocAligned(5L * Inkling2LoraFixture.Hidden), Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW - 1));
        Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).Forward(Prompt, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], -1, null, wrong));
        Assert.Equal(0, m.Length);   // refused before the sequence advanced
        wrong.Dispose();
    }
}
