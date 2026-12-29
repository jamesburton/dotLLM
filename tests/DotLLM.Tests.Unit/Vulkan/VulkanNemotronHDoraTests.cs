using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using DotLLM.Core.Tensors;
using DotLLM.Core.Models;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.NemotronHLoraGpuFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// DoRA at every adapted site of the Vulkan Nemotron-H / Nemotron-H MoE host (#2375), on <see cref="Fx"/> (SSM projections F32, scale 1: the only SSM storage the Vulkan loader and a row-decodable DoRA
/// base share; routed-expert banks Q8_0, so the quantized path is exercised). Oracle: the CPU host on the F32-bank twin of the fixture (same values, F32 activations on both sides), whose DoRA is itself checked
/// against an adapter merged into the weights (NemotronHLoraTests.Dora, #2375). Per site group the Vulkan DoRA effect must equal the CPU's within the base floor, DoRA must differ from the plain-LoRA reading of
/// the same factors, and a dropped or shifted epilogue (mutants) must move the logits, so each assertion can fail.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanNemotronHDoraTests : IDisposable
{
    private const string Storage = nameof(Fx.SsmStorage.F32Unscaled);
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;
    private string _spv = "";
    private readonly bool _savedMmvq = VulkanNemotronHTransformerModel.MoeMmvqEnabled;

    public VulkanNemotronHDoraTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        VulkanNemotronHTransformerModel.MoeMmvqEnabled = _savedMmvq;
        for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
        _dev?.Dispose();
    }

    private void EnsureDevice()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spv);
        _dev ??= VulkanDevice.Create();
    }

    private Fx NewFx(bool f32Banks = false, string storage = Storage) { var fx = new Fx(f32Banks: f32Banks, ssm: Enum.Parse<Fx.SsmStorage>(storage)); _owned.Add(fx); return fx; }

    /// <summary>The CPU twin of a Vulkan fixture: F32 banks on the F32-indexed arm (no activation rounding), Q8_0 banks on the dp4a arm; NVFP4 SSM values as F32 (same scales).</summary>
    private NemotronHTransformerModel TwinCpu(string storage, bool mmvq = false)
    {
        var ssm = Enum.Parse<Fx.SsmStorage>(storage);
        var twin = new Fx(f32Banks: !mmvq, ssm: ssm == Fx.SsmStorage.Nvfp4Scaled ? Fx.SsmStorage.Nvfp4AsF32Scaled : ssm); _owned.Add(twin);
        return Cpu(twin);
    }

    private VulkanNemotronHTransformerModel Vk(Fx fx, bool mmvq = false)
    {
        EnsureDevice();
        VulkanNemotronHTransformerModel.MoeMmvqEnabled = mmvq;   // false: the F32-activation indexed MoE arm (the CPU twin's activations are F32 too); true: the dp4a decode arm production runs
        var vk = VulkanNemotronHTransformerModel.BuildFromPrebuiltWeights(_dev!, fx.Config, fx.Layers, fx.OutNorm, fx.Output, QuantizationType.F32, Fx.Vocab, Fx.Hidden, fx.Embed, QuantizationType.F32, _spv);
        _owned.Add(vk);
        Assert.True(vk.TrySetAllRowLogitsLimit(Fx.Prompt.Length), "FIXTURE BROKEN: the Vulkan model refused all-row logits");
        vk.CaptureRouting = true;
        vk.LoraTmpBf16Override = false;
        return vk;
    }

    private NemotronHTransformerModel Cpu(Fx twin) { var cpu = twin.BuildCpu(); _owned.Add(cpu); return cpu; }

    /// <summary>The DoRA adapter with <paramref name="src"/>'s factors (copied) and a magnitude per output row at <paramref name="lo"/>..<paramref name="hi"/> x the true row norm of <c>K W0 + s B A</c> (double, from the fixture's own base rows).</summary>
    private static LoraAdapter WithMagnitudes(Fx fx, LoraAdapter src, float lo = 0.6f, float hi = 1.6f, int seed = 5, Action<int, string, float[]>? edit = null)
    {
        var ad = new LoraAdapter(src.Name + "-dora", src.Rank, src.Alpha, ["fixture"]);
        foreach (var (layer, proj, _, w) in src.EnumerateWeights()!)
        {
            int rank = w.SiteRank > 0 ? w.SiteRank : src.Rank, i = w.InputDim, o = w.OutputDim;
            nint a = LoraAdapter.AllocAligned((long)o * rank), b = LoraAdapter.AllocAligned((long)rank * i), mh = LoraAdapter.AllocAligned(o);
            new ReadOnlySpan<float>((void*)w.AHandle, o * rank).CopyTo(new Span<float>((void*)a, o * rank));
            new ReadOnlySpan<float>((void*)w.BHandle, rank * i).CopyTo(new Span<float>((void*)b, rank * i));
            float s = ((ILoraAdapter)src).ScaleFor(in w);
            var site = NemotronHDoraBase.Resolve(fx.Layers, Fx.Hidden, layer, proj)!.Value;
            var row = new float[i]; var rng = new Random(seed * 1000 + layer * 31 + StableHash(proj));   // per-SITE magnitudes: the experts of a bank must differ, or a wrong-expert lookup is invisible
            var m = new float[o];
            for (int r = 0; r < o; r++)
            {
                Dequantize.ToFloat32(site.Weight + (nint)(r * Dequantize.RowByteSize(i, site.QuantType)), i, site.QuantType, row);
                double ss = 0;
                for (int c = 0; c < i; c++)
                {
                    double d = 0; for (int k = 0; k < rank; k++) d += (double)((float*)a)[r * rank + k] * ((float*)b)[k * i + c];
                    double e = site.BaseScale * (double)row[c] + s * d; ss += e * e;
                }
                m[r] = (float)(Math.Sqrt(ss) * (lo + (hi - lo) * rng.NextDouble()));
            }
            edit?.Invoke(layer, proj, m);
            for (int r = 0; r < o; r++) ((float*)mh)[r] = m[r];
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, i, o, MagnitudeHandle: mh, SiteRank: w.SiteRank, SiteScale: w.SiteScale));
        }
        return ad;
    }

    private static int StableHash(string s) { int h = 17; foreach (char c in s) h = h * 31 + c; return h & 0xFFFFF; }

    private const string Nvfp4 = nameof(Fx.SsmStorage.Nvfp4Scaled);

    /// <summary>Every site group on the scale-1 F32 SSM fixture, plus the two SSM projections on the NVFP4 fixture whose per-tensor scale K is 0.5 / 2 (the only K != 1 storage the Vulkan loader accepts).</summary>
    public static IEnumerable<object[]> Cases()
        => Fx.CrossCheckGroups().Select(g => new object[] { Storage, g })
            .Concat(new[] { "in_proj", "out_proj" }.Select(g => new object[] { Nvfp4, g }));

    /// <summary>Clean-run bound on |Vulkan effect - CPU effect|: three times the base Vulkan-vs-CPU floor plus a small absolute and a CPU-effect-relative (0.08%) term (the clean runs measured 0.0003..0.0039, 3x or more inside it) (measured clean error in the PR; the mutants must clear it).</summary>
    private static float Tolerance(float floor, float cEffect) => 3f * floor + 0.002f + 0.0008f * cEffect;

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void Group_DoraEffectMatchesTheCpu_AndPlainLoraAndTheMutantsDiffer(string storage, string group)
    {
        var fx = NewFx(storage: storage); var vk = Vk(fx);
        var cpu = TwinCpu(storage);
        using var plain = Fx.GroupAdapter(group);
        // the router site moves the expert selection: keep its magnitudes close to the norm (a flipped top-k is a fixture failure, not a DoRA result)
        bool router = group == NemotronHLora.Router, experts = group.StartsWith("experts:", StringComparison.Ordinal);
        using var ad = WithMagnitudes(fx, plain, router ? 0.97f : 0.6f, router ? 1.03f : 1.6f);
        float[] vb = Fx.Run(vk, null), cb = Fx.Run(cpu, null);
        float floor = Fx.MaxDiff(vb, cb, "base Vulkan vs CPU");
        long tok0 = vk.DoraEpilogueRecords, exp0 = vk.DoraExpertEpilogueRecords;
        float[] va = Fx.Run(vk, ad), ca = Fx.Run(cpu, ad);
        var recordedToken = vk.DoraEpilogueRecords - tok0; var recordedExperts = vk.DoraExpertEpilogueRecords - exp0;
        float vEffect = Fx.MaxDiff(va, vb, "Vulkan DoRA effect"), cEffect = Fx.MaxDiff(ca, cb, "CPU DoRA effect");
        float[] cpuEffect = Fx.Sub(ca, cb);
        float cross = Fx.MaxDiff(Fx.Sub(va, vb), cpuEffect, "effect Vulkan vs CPU");
        float asPlain = Fx.MaxDiff(va, Fx.Run(vk, plain), "DoRA vs its plain-LoRA reading");
        float Mutant(VulkanNemotronHTransformerModel.DoraMutantNh m)
        {
            vk.DoraMutation = m;
            try { return Fx.MaxDiff(Fx.Sub(Fx.Run(vk, ad), vb), cpuEffect, m.ToString()); } finally { vk.DoraMutation = VulkanNemotronHTransformerModel.DoraMutantNh.None; }
        }
        float dropped = Mutant(VulkanNemotronHTransformerModel.DoraMutantNh.DropEpilogue), shifted = Mutant(VulkanNemotronHTransformerModel.DoraMutantNh.ShiftedG);
        float wrongExpert = experts ? Mutant(VulkanNemotronHTransformerModel.DoraMutantNh.WrongExpert) : float.NaN;
        float droppedK = float.NaN;
        if (storage == Nvfp4)
        {
            // K left out of ||K W0 + s B A||: a fresh adapter object (g is cached per adapter), so the cache builds g again under the mutant
            using var ad2 = WithMagnitudes(fx, plain, 0.6f, 1.6f);
            vk.DoraStore.Mutant = DoraScaleCache.DoraMutant.DropBaseScale;
            try { droppedK = Fx.MaxDiff(Fx.Sub(Fx.Run(vk, ad2), vb), cpuEffect, "g without K"); } finally { vk.DoraStore.Mutant = DoraScaleCache.DoraMutant.None; }
        }
        float tol = Tolerance(floor, cEffect);
        _output.WriteLine($"{storage}/{group}: Vulkan effect {vEffect:G4}, CPU effect {cEffect:G4}, difference {cross:G3} (tolerance {tol:G3}), base floor {floor:G3}, vs plain {asPlain:G3}, " +
            $"mutants vs CPU effect: dropped {dropped:G3}, shifted {shifted:G3}, wrong expert {wrongExpert:G3}, g without K {droppedK:G3}; epilogues {recordedToken}+{recordedExperts}");
        Assert.True(floor < 0.02f, $"FIXTURE BROKEN: base Vulkan-vs-CPU {floor}");
        Assert.True(vEffect > Fx.MinEffect, $"{group}: DoRA must move the Vulkan logits ({vEffect})");
        Assert.True(recordedToken + recordedExperts > 0, $"{group}: no DoRA epilogue was recorded");
        Assert.True(experts ? recordedExperts > 0 : recordedToken > 0, $"{group}: the wrong epilogue kind ran");
        Assert.True(cross < tol, $"{group}: Vulkan DoRA effect differs from the CPU's by {cross} (tolerance {tol})");
        Assert.True(asPlain > Fx.MinEffect, $"{group}: DoRA equals plain LoRA, the magnitude is not exercised");
        // each mutant must miss the CPU by more than the tolerance the clean run met: the assertion above can fail
        Assert.True(dropped > tol, $"{group}: a dropped epilogue stays within the tolerance ({dropped} vs {tol})");
        Assert.True(shifted > tol, $"{group}: a shifted g stays within the tolerance ({shifted} vs {tol})");
        if (experts) Assert.True(wrongExpert > tol, $"{group}: a wrong-expert table lookup stays within the tolerance ({wrongExpert} vs {tol})");
        if (storage == Nvfp4) Assert.True(droppedK > tol, $"{group}: a g computed without the per-tensor scale K stays within the tolerance ({droppedK} vs {tol})");
    }

    private static unsafe float[] Last(ITensor t, int v) => new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * v, v).ToArray();

    /// <summary>Prefills <c>Prompt[..^1]</c>, then decodes the last prompt token (seqLen 1) under <paramref name="ad"/>: the last logits row.</summary>
    private static float[] Decode(IModel m, ILoraAdapter? ad)
    {
        int n = Fx.Prompt.Length;
        m.ResetSequenceState();
        using (var _ = m.Forward(Fx.Prompt.AsSpan(0, n - 1), Enumerable.Range(0, n - 1).ToArray(), -1, null, ad)) { }
        using var t = m.Forward(Fx.Prompt.AsSpan(n - 1, 1), [n - 1], -1, null, ad);
        return Last(t, Fx.Vocab);
    }

    public static IEnumerable<object[]> DecodeCases()
    {
        foreach (bool mmvq in new[] { false, true })
            foreach (string g in new[] { "in_proj", "experts:up_proj", "experts:down_proj", NemotronHLora.SharedDown })
                yield return new object[] { Storage, g, mmvq };
        yield return new object[] { Nvfp4, "out_proj", false };   // K != 1 at seqLen 1
    }

    /// <summary>
    /// Decode (seqLen 1, a recurrent step plus a KV position) on both MoE arms: the F32-indexed arm and the dp4a MMVQ arm production decode runs. The expert epilogue rides on the
    /// same expanded-row buffers either way; the dp4a arm is held to the looser base bound the LoRA suite uses for it (Q8_1 vs Q8_0 activation rounding).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(DecodeCases))]
    public void Decode_DoraEffectMatchesTheCpu_OnBothMoeArms_AndDroppedEpilogueDiffers(string storage, string group, bool mmvq)
    {
        var fx = NewFx(storage: storage); var vk = Vk(fx, mmvq);
        var cpu = TwinCpu(storage, mmvq);
        using var plain = Fx.GroupAdapter(group);
        using var ad = WithMagnitudes(fx, plain);
        float[] vb = Decode(vk, null), cb = Decode(cpu, null);
        float floor = Fx.MaxDiff(vb, cb, "decode base Vulkan vs CPU");
        long tok0 = vk.DoraEpilogueRecords, exp0 = vk.DoraExpertEpilogueRecords;
        float[] va = Decode(vk, ad), ca = Decode(cpu, ad);
        long recorded = vk.DoraEpilogueRecords - tok0 + vk.DoraExpertEpilogueRecords - exp0;
        bool experts = group.StartsWith("experts:", StringComparison.Ordinal);
        float vEffect = Fx.MaxDiff(va, vb), cEffect = Fx.MaxDiff(ca, cb), cross = Fx.MaxDiff(Fx.Sub(va, vb), Fx.Sub(ca, cb));
        vk.DoraMutation = VulkanNemotronHTransformerModel.DoraMutantNh.DropEpilogue;
        float dropped = Fx.MaxDiff(Fx.Sub(Decode(vk, ad), vb), Fx.Sub(ca, cb));
        vk.DoraMutation = VulkanNemotronHTransformerModel.DoraMutantNh.None;
        float tol = mmvq ? 3f * floor + 0.02f + 0.03f * cEffect : Tolerance(floor, cEffect);
        _output.WriteLine($"decode {storage}/{group} mmvq={mmvq}: Vulkan effect {vEffect:G4}, CPU effect {cEffect:G4}, difference {cross:G3} (tolerance {tol:G3}), base floor {floor:G3}, dropped epilogue vs CPU effect {dropped:G3}, epilogues {recorded}");
        Assert.True(recorded > 0, "no DoRA epilogue was recorded at seqLen 1");
        Assert.True(experts ? vk.DoraExpertEpilogueRecords > exp0 : vk.DoraEpilogueRecords > tok0, "the wrong epilogue kind ran at seqLen 1");
        Assert.True(vEffect > Fx.MinEffect, $"decode: DoRA must move the Vulkan logits ({vEffect})");
        Assert.True(cross < tol, $"decode {group} mmvq={mmvq}: Vulkan DoRA effect differs from the CPU's by {cross} (tolerance {tol})");
        Assert.True(dropped > tol, $"decode {group} mmvq={mmvq}: a dropped epilogue stays within the tolerance ({dropped} vs {tol})");
    }

    /// <summary>
    /// ForwardBatch under DoRA: one request equals the model's own Forward (last row), and a batch of an adapted and a plain request each equals its per-request forward, with
    /// epilogues recorded for the adapted one only. The adapter covers every site, routed experts included.
    /// </summary>
    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnDora_LikeForward_AndDroppedEpilogueDiffers()
    {
        var fx = NewFx(); var vk = Vk(fx);
        using var plain = Fx.RandomAdapter("fb", Fx.AllSites());
        using var ad = WithMagnitudes(fx, plain);
        int[] pos = Enumerable.Range(0, Fx.Prompt.Length).ToArray();
        int v = Fx.Vocab;
        float[] direct = Fx.Run(vk, ad), baseLogits = Fx.Run(vk, null);
        long tok0 = vk.DoraEpilogueRecords, exp0 = vk.DoraExpertEpilogueRecords;
        vk.ResetSequenceState();
        var outs = ((IModel)vk).ForwardBatch([new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, Adapter = ad, LastTokenLogitsOnly = true }], -1);
        try
        {
            float[] last = Last(outs[0], v);
            float e1 = Fx.MaxDiff(last, direct[^v..], "single"), eff = Fx.MaxDiff(last, baseLogits[^v..], "effect");
            _output.WriteLine($"single request: |batch - Forward| {e1:G3}, effect {eff:G4}, epilogues {vk.DoraEpilogueRecords - tok0}+{vk.DoraExpertEpilogueRecords - exp0}");
            Assert.True(e1 < 1e-5f, $"ForwardBatch did not apply the DoRA adapter like Forward ({e1})");
            Assert.True(eff > Fx.MinEffect);
            Assert.True(vk.DoraEpilogueRecords > tok0 && vk.DoraExpertEpilogueRecords > exp0, "ForwardBatch recorded no DoRA epilogue (token-level and expert)");
        }
        finally { foreach (var t in outs) t.Dispose(); }

        float refA, refB;
        float[] ra, rb;
        using (var s = vk.CreateSsmState()) using (var t = vk.ForwardAdapted(Fx.Prompt, pos, -1, null, s, ad)) ra = Last(t, v);
        using (var s = vk.CreateSsmState()) using (var t = vk.ForwardAdapted(Fx.Prompt, pos, -1, null, s, null)) rb = Last(t, v);
        using var sa = vk.CreateSsmState(); using var sb = vk.CreateSsmState();
        long tok1 = vk.DoraEpilogueRecords;
        var two = ((IModel)vk).ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = sa, Adapter = ad, LastTokenLogitsOnly = true },
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = sb, Adapter = null, LastTokenLogitsOnly = true },
        ], -1);
        try
        {
            refA = Fx.MaxDiff(Last(two[0], v), ra, "adapted"); refB = Fx.MaxDiff(Last(two[1], v), rb, "plain");
            _output.WriteLine($"two requests: adapted {refA:G3}, plain {refB:G3}, adapted-vs-plain {Fx.MaxDiff(ra, rb):G4}, epilogues {vk.DoraEpilogueRecords - tok1}");
            Assert.True(refA < 1e-5f && refB < 1e-5f, $"ForwardBatch with a DoRA and a plain request: adapted {refA}, plain {refB}");
            Assert.True(Fx.MaxDiff(ra, rb) > Fx.MinEffect, "the two requests must differ");
        }
        finally { foreach (var t in two) t.Dispose(); }

        // a dropped epilogue must break the single-request equality (the equality can fail)
        vk.DoraMutation = VulkanNemotronHTransformerModel.DoraMutantNh.DropEpilogue;
        vk.ResetSequenceState();
        var mut = ((IModel)vk).ForwardBatch([new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, Adapter = ad, LastTokenLogitsOnly = true }], -1);
        try { Assert.True(Fx.MaxDiff(Last(mut[0], v), direct[^v..]) > Fx.MinEffect, "a dropped epilogue in ForwardBatch is not detected"); }
        finally { vk.DoraMutation = VulkanNemotronHTransformerModel.DoraMutantNh.None; foreach (var t in mut) t.Dispose(); }
    }

    /// <summary>
    /// The routed-expert epilogue kernel against its formula <c>y[n, c] *= g[indices[n]][c]</c>, exactly (one F32 multiply). Odd <c>cols</c> puts every odd expert's table row
    /// mid-word; indices <c>-1</c> and <c>numExperts</c> must leave their rows untouched. A shifted column, a wrong expert row (e + 1, e + 2) and a missing epilogue all differ.
    /// </summary>
    [SkippableFact]
    public void ExpertsEpilogueKernel_MatchesTheFormula_OddColsAndOutOfRangeIndices_AndTheMutantsFail()
    {
        EnsureDevice();
        const int rows = 9, cols = 37, numExperts = 5;
        int[] idx = [0, 1, 2, 3, 4, -1, 5, 3, 1];
        var rng = new Random(23);
        var g = new Half[(numExperts * cols + 1) & ~1];
        for (int i = 0; i < numExperts * cols; i++) g[i] = (Half)(0.3f + 2.2f * (float)rng.NextDouble());
        var y0 = Enumerable.Range(0, rows * cols).Select(_ => (float)rng.NextDouble() * 6f - 3f).ToArray();
        var expect = new float[rows * cols];
        for (int n = 0; n < rows; n++)
            for (int c = 0; c < cols; c++)
                expect[n * cols + c] = idx[n] < 0 || idx[n] >= numExperts ? y0[n * cols + c] : (float)g[idx[n] * cols + c] * y0[n * cols + c];
        using var k = LoraDoraEpilogueExpertsKernel.Create(_dev!, _spv);
        float[] Run(bool shift, int expertOffset)
        {
            using var gb = _dev!.Allocate(Math.Max(256, g.Length * 2L)); _dev.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(g.AsSpan()), gb);
            using var yb = _dev.Allocate(rows * cols * 4L); _dev.Upload(y0, yb);
            using var ib = _dev.Allocate(256); _dev.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(idx.AsSpan()), ib);
            LoraDoraEpilogueExpertsKernel.TestShiftG = shift; LoraDoraEpilogueExpertsKernel.TestExpertOffset = expertOffset;
            try { k.Launch(gb, yb, ib, rows, cols, numExperts); } finally { LoraDoraEpilogueExpertsKernel.TestShiftG = false; LoraDoraEpilogueExpertsKernel.TestExpertOffset = 0; }
            var o = new float[rows * cols]; _dev.Download(yb, o); return o;
        }
        int Diffs(float[] x) => x.Where((v, i) => v != expect[i]).Count();
        int clean = Diffs(Run(false, 0)), shifted = Diffs(Run(true, 0)), plusOne = Diffs(Run(false, 1)), plusTwo = Diffs(Run(false, 2));
        int untouched = Diffs(y0);   // the epilogue dropped entirely
        _output.WriteLine($"elements differing from the formula: clean {clean}, shifted column {shifted}, expert+1 {plusOne}, expert+2 {plusTwo}, no epilogue {untouched} (of {rows * cols})");
        Assert.Equal(0, clean);
        Assert.True(shifted > rows, "a shifted column must differ");
        Assert.True(plusOne > 5 * cols && plusTwo > 5 * cols, "a wrong expert table row must differ on (nearly) every in-range row");
        Assert.True(untouched > 5 * cols, "a dropped epilogue must differ");
    }

    /// <summary>
    /// A DoRA adapter with a site that carries no magnitude is refused whole, naming the layer and the site (a malformed adapter, intrinsic to DoRA): nothing runs as a partly-DoRA model.
    /// </summary>
    [SkippableFact]
    public void AdapterWithAMagnitudelessSite_IsRefusedNamingTheSite()
    {
        var fx = NewFx(); var vk = Vk(fx);
        using var plain = Fx.RandomAdapter("mixed", [(Fx.Group("in_proj").First().Layer, "in_proj"), (Fx.Group("q_proj").First().Layer, "q_proj")]);
        string stripped = "q_proj"; int strippedLayer = Fx.Group("q_proj").First().Layer;
        using var ad = WithMagnitudes(fx, plain, edit: null);
        // drop the magnitude of one site: rebuild that entry as a plain LoRA entry in the same adapter
        var mixed = new LoraAdapter("mixed-dora", plain.Rank, plain.Alpha, ["fixture"]);
        foreach (var (layer, proj, _, w) in ad.EnumerateWeights()!)
            mixed.AddLayerWeights(layer, proj, layer == strippedLayer && proj == stripped ? new LoraLayerWeights(w.AHandle, w.BHandle, w.InputDim, w.OutputDim, SiteRank: w.SiteRank, SiteScale: w.SiteScale) : w);
        var ex = Assert.Throws<LoraNotSupportedException>(() => vk.RequireAdapterAcceptable(mixed));
        _output.WriteLine(ex.Message);
        Assert.Contains($"layer {strippedLayer} 'q_proj' has no magnitude vector", ex.Message);
    }

    /// <summary>The host's DoRA store admits the quantized bases a Nemotron-H model can carry (MXFP4 routed banks, NVFP4 SSM projections), so neither is a refusal; the expert-kernel gap for MXFP4 banks is separate (#402 / #1038).</summary>
    [SkippableFact]
    public void HostStore_AdmitsMxfp4AndNvfp4Bases_AsTheOtherHostsDo()
    {
        var vk = Vk(NewFx());
        Assert.True(vk.DoraStore.Admits(QuantizationType.MXFP4));
        Assert.True(vk.DoraStore.Admits(QuantizationType.NVFP4));
        Assert.False(vk.DoraStore.Admits(QuantizationType.I2_S));
        Assert.False(new DoraScaleCache(null).Admits(QuantizationType.MXFP4));   // the default stays closed: a host opts in
    }

    [SkippableFact]
    public void AdapterSwitch_IsExact_BaseAfterDoraIsBitIdentical_AndScaleZeroStillAppliesG()
    {
        var fx = NewFx(); var vk = Vk(fx);
        using var pa = Fx.RandomAdapter("a", Fx.NonExpertSites(), seed: 11); using var pb = Fx.RandomAdapter("b", Fx.NonExpertSites(), seed: 12);
        using var a = WithMagnitudes(fx, pa, seed: 1); using var b = WithMagnitudes(fx, pb, seed: 2);
        float[] baseRun = Fx.Run(vk, null), ra = Fx.Run(vk, a), rb = Fx.Run(vk, b), ra2 = Fx.Run(vk, a);
        Assert.True(Fx.MaxDiff(ra, ra2) == 0f, "adapter A after B differs from A before B: a stale g");
        Assert.True(Fx.MaxDiff(ra, rb) > Fx.MinEffect, "fixture: the two adapters must differ");
        float[] again = Fx.Run(vk, null);
        for (int i = 0; i < baseRun.Length; i++) Assert.True(baseRun[i] == again[i], $"base after DoRA differs at {i}");
        // scale 0: the delta vanishes, g does not
        using var p0 = Fx.RandomAdapter("z", Fx.NonExpertSites(), alpha: 0f);
        using var z = WithMagnitudes(fx, p0, seed: 3);
        var cpu = Cpu(NewFx(f32Banks: true));
        float[] vz = Fx.Run(vk, z), cz = Fx.Run(cpu, z);
        float eff = Fx.MaxDiff(vz, baseRun, "scale-0 effect");
        _output.WriteLine($"scale 0: effect {eff:G4}, Vulkan vs CPU {Fx.MaxDiff(vz, cz):G3}");
        Assert.True(eff > Fx.MinEffect, "scale 0 must still apply g");
        Assert.True(Fx.MaxDiff(vz, cz) < 3f * Fx.MaxDiff(baseRun, Fx.Run(cpu, null)) + 0.03f);
    }

    [SkippableTheory]
    [InlineData(0.0, true)]
    [InlineData(0.005, true)]
    [InlineData(0.5, false)]
    public void ZeroNormRow_UsesTheSharedRule_OnThisHost(double frac, bool accepted)
    {
        const int row = 3;
        int l = Fx.Group("in_proj").First().Layer;
        var fx = NewFx(); var twin = NewFx(f32Banks: true);
        var (inD, outD) = Fx.Dims(l, "in_proj");
        foreach (var f in new[] { fx, twin }) { float* w = (float*)f.Mats[(l, "in_proj")]; for (int c = 0; c < inD; c++) w[row * inD + c] = 0f; }
        var vk = Vk(fx);
        using var plain = Fx.RandomAdapter("zr", [(l, "in_proj")]);
        foreach (var (_, _, _, w) in plain.EnumerateWeights()!) for (int k = 0; k < plain.Rank; k++) ((float*)w.AHandle)[row * plain.Rank + k] = 0f;   // effective row exactly zero
        using var ad = WithMagnitudes(fx, plain, edit: (layer, proj, m) =>
        {
            var others = Enumerable.Range(0, outD).Where(r => r != row).Select(r => (double)m[r]).OrderBy(x => x).ToArray();
            m[row] = (float)(frac * others[others.Length / 2] / 1.1);   // ~ frac x the median row norm (magnitudes were drawn at 0.6..1.6 x the norm)
        });
        if (!accepted)
        {
            var ex = Assert.Throws<LoraNotSupportedException>(() => vk.RequireAdapterAcceptable(ad));
            Assert.Contains("in_proj", ex.Message); Assert.Contains($"row {row}", ex.Message); Assert.Contains("does not belong to this model", ex.Message);
            return;
        }
        var cpu = Cpu(twin);
        float[] vb = Fx.Run(vk, null), va = Fx.Run(vk, ad), ca = Fx.Run(cpu, ad), cb = Fx.Run(cpu, null);
        float cross = Fx.MaxDiff(Fx.Sub(va, vb), Fx.Sub(ca, cb)), eff = Fx.MaxDiff(va, vb);
        _output.WriteLine($"zero row, m = {frac:P1} of the median: effect {eff:G4}, Vulkan vs CPU effect difference {cross:G3}; {vk.DoraStore.LastZeroRowReport}");
        Assert.True(eff > Fx.MinEffect); Assert.True(cross < 0.03f + 0.03f * eff);
        Assert.Contains("1 zero-norm rows accepted with g = 1", vk.DoraStore.LastZeroRowReport ?? "(no report)");
    }
}
