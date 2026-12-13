using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using F = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA Mamba-3 host (#2164): the CUDA mirror of <c>Mamba3LoraTests</c>, on the same two-layer SISO and MIMO fixtures (<see cref="Mamba3LoraFixture"/>). The CPU model (itself checked against
/// merged weights by that suite) is the oracle; every adapter is built with F16-narrowed factors, exactly what the device holds, so the two run the SAME values and differ only by accumulation order.
/// Covers each site group, all sites, both stage-1 tmp modes, zero-scale identity, the hook mutants (skip all, skip non-expert, wrong layer, dropped scale) which must each fail parity, admission,
/// <c>ForwardBatch</c> and the state-to-adapter binding. The CUDA model returns the last token's logits only.
/// Run <c>CudaMamba3LoraKernelTests</c> first, in its own process (a CUDA 716 fault is sticky for the process). Every test prints its measured error.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaMamba3LoraTests : IDisposable
{
    private const float AbsTol = 2e-3f, EffectFrac = 0.003f, BfEffectFrac = 0.02f, MutantFrac = 0.05f, EffectMin = 1e-3f;
    private readonly ITestOutputHelper _out;
    private readonly List<string> _files = [];
    public CudaMamba3LoraTests(ITestOutputHelper output) => _out = output;
    public void Dispose() { foreach (string f in _files) try { File.Delete(f); } catch (IOException) { } }

    public static IEnumerable<object[]> Shapes() => [[false], [true]];

    private static bool Cuda() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out nint h) && Free(h) && DeviceOk()
        : NativeLibrary.TryLoad("libcuda.so.1", out nint h2) && Free(h2) && DeviceOk();
    private static bool Free(nint h) { NativeLibrary.Free(h); return true; }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool DeviceOk() => CudaDevice.IsAvailable();

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private string Fixture(F.Shape s)
    {
        string p = Path.Combine(Path.GetTempPath(), $"dotllm-cudam3lora-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        _files.Add(p);
        F.WriteFixture(s, p);
        return p;
    }

    private static float MaxDiff(float[] a, float[] b) { Assert.Equal(a.Length, b.Length); float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }
    private static float[] Copy(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])).ToArray();
    private static int[] Pos => Enumerable.Range(0, F.Prompt.Length).ToArray();

    /// <summary>The CPU oracle; <paramref name="bf16Tmp"/> rounds the stage-1 tmp to BF16 exactly as the GPU kernels' BF16 mode (the CPU prediction of that mode).</summary>
    private static float[] Cpu(F.Shape s, string path, ILoraAdapter? adapter, bool bf16Tmp = false)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = Mamba3TransformerModel.FromLoadedWeights(F.Config(s), F.LoadWeights(s, sf), sf);
        m.LoraEmulateBf16Tmp = bf16Tmp;
        using ITensor r = ((IModel)m).Forward(F.Prompt, Pos, -1, null, adapter);
        return Copy(r)[^F.Vocab..];
    }

    private static CudaMamba3TransformerModel Build(F.Shape s, string path, out SafetensorsFile sf)
    {
        sf = SafetensorsFile.Open(path);
        return CudaMamba3TransformerModel.LoadFromSafetensors(sf, F.Config(s), 0, Ptx());
    }

    private static IEnumerable<(int, string)> Sites(string group) => F.AllSites().Where(x => group == "*" || x.Item2 == group);

    /// <summary>
    /// Runs the prompt on a fresh CUDA model; <paramref name="configure"/> runs first (mutants, tmp mode), <paramref name="inspect"/> after (applied-site counts). The stage-1 tmp is
    /// pinned to F32 first: the product default became BF16 with #2142, which moved the all-sites group by the BF16 rounding (CPU-predicted 0.0104 SISO / 0.0045 MIMO, measured
    /// on the RTX 3060 at 97b2d8ab to the same digits) past the F32-tmp bounds. BF16 is checked by <see cref="Bf16Tmp_MatchesTheCpuBf16Prediction_AndIsTheDefault"/>.
    /// </summary>
    private static float[] Gpu(F.Shape s, string path, ILoraAdapter? adapter, Action<CudaMamba3TransformerModel>? configure = null, Action<CudaMamba3TransformerModel>? inspect = null)
    {
        using var model = Build(s, path, out var sf);
        using (sf)
        {
            model.LoraTmpBf16Override = false;
            configure?.Invoke(model);
            using ITensor r = ((IModel)model).Forward(F.Prompt, Pos, -1, null, adapter);
            var o = Copy(r);
            inspect?.Invoke(model);
            return o;
        }
    }

    // ───────────────────────── per-site rank and scale (#2172, #2207) ─────────────────────────

    // layer 0 in_proj: rank 2; layer 0 out_proj: rank 3 with its own scale 1.5; layer 1: the adapter maximum, rank 5. Adapter-wide alpha / rank = 0.8.
    private static (int Rank, float? Scale) MixedSite((int Layer, string Proj) x)
        => x.Layer == 0 ? (x.Proj == "in_proj" ? (2, (float?)null) : (3, 1.5f)) : (F.Rank, null);

    /// <summary>RTX 3060 filter: <c>FullyQualifiedName~CudaMamba3LoraTests.PerSiteRankAndScale</c>.</summary>
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void PerSiteRankAndScale_MatchTheCpuModel(bool mimo)
    {
        Skip.IfNot(Cuda() && Ptx() is not null, "no CUDA device / PTX");
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, null);
        using var ad = F.AdapterPerSite(s, "mixed", MixedSite, alpha: 4f, amp: 2f, narrowToF16: true);
        float[] a = Gpu(s, path, ad), c = Cpu(s, path, ad);
        float effect = MaxDiff(a, baseLogits), err = MaxDiff(a, c);
        _out.WriteLine($"mimo={mimo} per-site: effect {effect:G4}, CUDA-vs-CPU {err:G3}");
        Assert.True(effect > EffectMin * 50, $"degenerate fixture: effect {effect}");
        Assert.True(err < AbsTol + EffectFrac * effect, $"per-site rank / scale not honoured: CUDA differs from the CPU model by {err}");
    }

    /// <summary>RTX 3060 filter: <c>FullyQualifiedName~CudaMamba3LoraTests.ZeroScaleSite</c>.</summary>
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void ZeroScaleSite_WithPoisonedFactors_KeepsTheBaseProjection(bool mimo)
    {
        Skip.IfNot(Cuda() && Ptx() is not null, "no CUDA device / PTX");
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, null);
        using var poisoned = F.AdapterPerSite(s, "poison", _ => (3, 0f), alpha: 3f, poisonZeroScale: true, narrowToF16: true);
        float[] z = Gpu(s, path, poisoned);
        for (int i = 0; i < z.Length; i++) Assert.True(baseLogits[i] == z[i], $"zero-scale site changed logit {i}: {baseLogits[i]} vs {z[i]}");
        // The live site's factors are drawn at LiveAmp. At amp 2 (#2182 first draft) the one live site moved the logits by 0.0061 (MIMO) / 0.0419 (SISO) on BOTH the GPU and the CPU oracle
        // (GPU-vs-CPU 3e-8 / 1e-7, no NaN), under the 0.05 precondition: a too-weak fixture, not a product fault. The effect is judged by the CPU oracle, with margin.
        using var one = F.AdapterPerSite(s, "one", x => (3, x is (1, "out_proj") ? null : 0f), alpha: 3f, amp: LiveAmp, poisonZeroScale: true, narrowToF16: true);
        float[] o = Gpu(s, path, one, inspect: m => Assert.Equal(1, m.StagedLoraHook!.AppliedSites)), c = Cpu(s, path, one);
        float oracleEffect = MaxDiff(c, Cpu(s, path, null)), effect = MaxDiff(o, baseLogits), err = MaxDiff(o, c);
        _out.WriteLine($"mimo={mimo} one live site: CPU oracle effect {oracleEffect:G4}, GPU effect {effect:G4}, GPU-vs-CPU {err:G3}, GPU NaN {o.Count(float.IsNaN)}");
        Assert.True(oracleEffect > F.GpuMinSiteEffect * 3, $"PRECONDITION: the live site moves the CPU logits by only {oracleEffect}");
        Assert.True(effect > F.GpuMinSiteEffect, $"the live site must move the logits (GPU effect {effect}, CPU oracle {oracleEffect}, NaN {o.Count(float.IsNaN)})");
        Assert.True(err < AbsTol + EffectFrac * oracleEffect, $"the live site must match the CPU model (differs by {err})");
    }

    private const float LiveAmp = 12f;

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void EverySiteAlone_AndEveryGroup_MatchesTheCpuModel(bool mimo)
    {
        Skip.IfNot(Cuda() && Ptx() is not null, "no CUDA device / PTX");
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, null);
        float[] cpuBase = Cpu(s, path, null);
        _out.WriteLine($"mimo={mimo} base: CUDA-vs-CPU {MaxDiff(baseLogits, cpuBase):G3}");
        var cases = F.AllSites().Select(x => ($"L{x.Item1} {x.Item2}", (IEnumerable<(int, string)>)new[] { x }))
            .Concat(new[] { "in_proj", "out_proj", "*" }.Select(g => ($"group {g}", Sites(g))));
        var failures = new List<string>();
        foreach (var (name, sites) in cases)
        {
            using var ad = F.Adapter(s, "site", sites, narrowToF16: true, gpuAmp: true);
            long applied = -1;
            float[] a = Gpu(s, path, ad, inspect: m => applied = m.StagedLoraHook!.AppliedSites);
            float[] c = Cpu(s, path, ad);
            float oracleEffect = MaxDiff(c, cpuBase), effect = MaxDiff(a, baseLogits), err = MaxDiff(a, c);
            float bound = AbsTol + EffectFrac * oracleEffect;
            _out.WriteLine($"mimo={mimo} {name}: CPU effect {oracleEffect:G4}, CUDA effect {effect:G4}, CUDA-vs-CPU {err:G3} (bound {bound:G3}), applied sites {applied}");
            if (oracleEffect <= F.GpuMinSiteEffect) failures.Add($"{name}: PRECONDITION the CPU oracle moves the logits by only {oracleEffect}");
            else if (applied != sites.Count()) failures.Add($"{name}: {applied} sites applied, {sites.Count()} expected");
            else if (effect <= F.GpuMinSiteEffect * 0.5f) failures.Add($"{name}: the CUDA adapter does not apply this site (effect {effect})");
            else if (err >= bound) failures.Add($"{name}: CUDA runtime LoRA differs from the CPU model by {err} (bound {bound})");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Bf16Tmp_MatchesTheCpuBf16Prediction_AndIsTheDefault(bool mimo)
    {
        Skip.IfNot(Cuda() && Ptx() is not null, "no CUDA device / PTX");
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, null);
        using var ad = F.Adapter(s, "bf", F.AllSites(), gpuAmp: true, narrowToF16: true);
        float[] a = Gpu(s, path, ad, configure: m => m.LoraTmpBf16Override = true);
        float[] dflt = Gpu(s, path, ad, configure: m => m.LoraTmpBf16Override = null);   // the product default (DOTLLM_LORA_TMP unset)
        float[] cpuF32 = Cpu(s, path, ad), cpuBf16 = Cpu(s, path, ad, bf16Tmp: true);
        float effect = MaxDiff(cpuF32, baseLogits), pred = MaxDiff(cpuBf16, cpuF32);
        float errPred = MaxDiff(a, cpuBf16), errF32 = MaxDiff(a, cpuF32);
        // vs the CPU BF16 prediction: F32 accumulation-order noise plus the odd tmp element whose BF16 rounding flips on a different F32 sum (a fraction of the prediction).
        float boundPred = AbsTol + EffectFrac * effect + 0.5f * pred, boundF32 = AbsTol + BfEffectFrac * effect;
        _out.WriteLine($"mimo={mimo} BF16 tmp: effect {effect:G4}, CPU BF16 prediction {pred:G3}; CUDA-vs-CPU-BF16 {errPred:G3} (bound {boundPred:G3}); CUDA-vs-CPU-F32 {errF32:G3} (bound {boundF32:G3}); default == BF16: {a.AsSpan().SequenceEqual(dflt)}");
        Assert.True(errPred < boundPred, $"CUDA BF16 tmp differs from the CPU BF16 prediction by {errPred}");
        Assert.True(errF32 < boundF32, $"CUDA BF16 tmp differs from the F32 CPU model by {errF32}");
        Assert.True(a.AsSpan().SequenceEqual(dflt), "the default tmp mode is not BF16 (DOTLLM_LORA_TMP unset)");
    }

    /// <summary>Mutants: skip in_proj only, skip out_proj only (host seam <c>LoraSkipSite</c>), wrong layer, unscaled delta (dropped <c>alpha / rank</c>), skip everything.</summary>
    public static IEnumerable<object[]> Mutants() =>
        new[] { false, true }.SelectMany(m => new[] { "SkipInProj", "SkipOutProj", nameof(CudaMoeLoraHook.Mutant.WrongLayer), nameof(CudaMoeLoraHook.Mutant.DropScale), nameof(CudaMoeLoraHook.Mutant.SkipAll) }
            .Select(x => new object[] { m, x }));

    private static void ApplyMutant(CudaMamba3TransformerModel m, string mutant)
    {
        switch (mutant)
        {
            case "SkipInProj": m.LoraSkipSite = "in_proj"; break;
            case "SkipOutProj": m.LoraSkipSite = "out_proj"; break;
            default: m.LoraMutation = Enum.Parse<CudaMoeLoraHook.Mutant>(mutant); break;
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_FailsTheCpuParity(bool mimo, string mutant)
    {
        Skip.IfNot(Cuda() && Ptx() is not null, "no CUDA device / PTX");
        var s = F.S(mimo); string path = Fixture(s);
        using var ad = F.Adapter(s, "m", F.AllSites(), gpuAmp: true, narrowToF16: true);
        float[] baseLogits = Gpu(s, path, null), cpu = Cpu(s, path, ad);
        float effect = MaxDiff(cpu, baseLogits);
        string? group = mutant switch { "SkipInProj" => "in_proj", "SkipOutProj" => "out_proj", _ => null };
        if (group is not null)
        {
            // Precondition: the skipped site group alone must move the CPU logits, so a surviving skip mutant means the device dropped that site, not that the site is inert.
            using var only = F.Adapter(s, "only", Sites(group), gpuAmp: true, narrowToF16: true);
            float siteEffect = MaxDiff(Cpu(s, path, only), Cpu(s, path, null));
            _out.WriteLine($"mimo={mimo} {mutant}: the {group} sites alone move the CPU logits by {siteEffect:G4}");
            Assert.True(siteEffect > F.GpuMinSiteEffect, $"PRECONDITION: the {group} sites alone move the logits by only {siteEffect}");
        }
        float[] bad = Gpu(s, path, ad, configure: m => ApplyMutant(m, mutant));
        float err = MaxDiff(bad, cpu);
        _out.WriteLine($"mimo={mimo} {mutant}: effect {effect:G4}, mutant error {err:G3} (bound {AbsTol + EffectFrac * effect:G3}, mutant must exceed {MutantFrac * effect:G3})");
        Assert.True(err > AbsTol + EffectFrac * effect && err > MutantFrac * effect, $"{mutant} survived");
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void ZeroScale_IsBitIdentical_AndAdmissionRefusesWhatCannotBeApplied(bool mimo)
    {
        Skip.IfNot(Cuda() && Ptx() is not null, "no CUDA device / PTX");
        var s = F.S(mimo); string path = Fixture(s);
        float[] b = Gpu(s, path, null);
        using var zero = F.Adapter(s, "z", F.AllSites(), gpuAmp: true, alpha: 0f, narrowToF16: true);
        float[] z = Gpu(s, path, zero);
        int changed = 0; for (int i = 0; i < b.Length; i++) if (b[i] != z[i]) changed++;
        _out.WriteLine($"mimo={mimo} zero-scale: {changed} of {b.Length} logits differ from the base forward (must be 0), max |diff| {MaxDiff(b, z):G3}");
        Assert.True(changed == 0, $"zero-scale adapter changed {changed} logits");
        using var model = Build(s, path, out var sf);
        using (sf)
        {
            var bad = new LoraAdapter("bad", F.Rank, F.Alpha, ["x"]);
            bad.AddLayerWeights(0, "o_proj", new LoraLayerWeights(LoraAdapter.AllocAligned((long)s.Hidden * F.Rank), LoraAdapter.AllocAligned((long)F.Rank * s.Hidden), s.Hidden, s.Hidden));
            using (bad) Assert.Contains("o_proj", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(bad)).Message);
            Assert.True(((IModel)model).SupportsRuntimeLora);
        }
    }

    /// <summary>
    /// #2164 review (HIGH): a batch is admitted whole before any request runs. Request 0 is valid (adapter A on a fresh state s0); request 1 has an unhooked site (<c>norm</c>)
    /// or a state already bound to another adapter. The batch must throw, and s0 must be untouched: unbound, and a later A forward on it equals A on a fresh state.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, "unhooked-site")]
    [InlineData(true, "foreign-bound-state")]
    public void ForwardBatch_RefusedRequest_RunsNoRequest_AndLeavesEveryStateUntouched(bool mimo, string refusal)
    {
        Skip.IfNot(Cuda() && Ptx() is not null, "no CUDA device / PTX");
        var s = F.S(mimo); string path = Fixture(s);
        using var a = F.Adapter(s, "A", F.AllSites(), gpuAmp: true, narrowToF16: true);
        using var b = F.Adapter(s, "B", F.AllSites(), gpuAmp: true, seed: 99, narrowToF16: true);
        using var model = Build(s, path, out var sf);
        using (sf)
        {
            var cfg = F.Config(s);
            using var s0 = new CudaMamba3StateCache(cfg.Mamba3Config!, F.Layers);
            using var s1 = new CudaMamba3StateCache(cfg.Mamba3Config!, F.Layers);
            using var fresh = new CudaMamba3StateCache(cfg.Mamba3Config!, F.Layers);
            ILoraAdapter second = a;
            LoraAdapter? bad = null;
            if (refusal == "unhooked-site")
            {
                bad = new LoraAdapter("bad", F.Rank, F.Alpha, ["x"]);
                bad.AddLayerWeights(0, "norm", new LoraLayerWeights(LoraAdapter.AllocAligned((long)s.Hidden * F.Rank), LoraAdapter.AllocAligned((long)F.Rank * s.Hidden), s.Hidden, s.Hidden));
                second = bad;
            }
            else using (model.ForwardWithAdapter([F.Prompt[0]], [0], -1, s1, b)) { }   // s1 now belongs to B
            try
            {
                var ex = Record.Exception(() => ((IModel)model).ForwardBatch(
                [
                    new SequenceForwardRequest { TokenIds = F.Prompt, Positions = Pos, KvCache = null!, Adapter = a, MambaState = s0 },
                    new SequenceForwardRequest { TokenIds = F.Prompt, Positions = Pos, KvCache = null!, Adapter = second, MambaState = s1 },
                ], -1));
                _out.WriteLine($"mimo={mimo} {refusal}: {ex?.GetType().Name}: {ex?.Message}");
                Assert.True(ex is LoraNotSupportedException or InvalidOperationException, $"expected a refusal, got {ex?.GetType().Name ?? "none"}");
                Assert.False(s0.AdapterBinding.IsBound, "request 0 ran before the batch was refused");
                float[] onS0, onFresh;
                using (var r = model.ForwardWithAdapter(F.Prompt, Pos, -1, s0, a)) onS0 = Copy(r);
                using (var r = model.ForwardWithAdapter(F.Prompt, Pos, -1, fresh, a)) onFresh = Copy(r);
                Assert.True(onS0.AsSpan().SequenceEqual(onFresh), "request 0 advanced its state before the batch was refused");
            }
            finally { bad?.Dispose(); }
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void ForwardBatch_AppliesEachRequestsAdapter_AndTheStateIsBoundToIt(bool mimo)
    {
        Skip.IfNot(Cuda() && Ptx() is not null, "no CUDA device / PTX");
        var s = F.S(mimo); string path = Fixture(s);
        using var ad = F.Adapter(s, "fb", F.AllSites(), gpuAmp: true, narrowToF16: true);
        using var other = F.Adapter(s, "other", F.AllSites(), gpuAmp: true, seed: 99, narrowToF16: true);
        float[] cpuAd = Cpu(s, path, ad), cpuBase = Cpu(s, path, null);
        using var model = Build(s, path, out var sf);
        model.LoraTmpBf16Override = false;   // F32 tmp for the tight CPU comparison (the BF16 default is checked by Bf16Tmp_...)
        using (sf)
        {
            var cfg = F.Config(s);
            using var s1 = new CudaMamba3StateCache(cfg.Mamba3Config!, F.Layers);
            using var s2 = new CudaMamba3StateCache(cfg.Mamba3Config!, F.Layers);
            var outs = ((IModel)model).ForwardBatch(
            [
                new SequenceForwardRequest { TokenIds = F.Prompt, Positions = Pos, KvCache = null!, Adapter = ad, MambaState = s1 },
                new SequenceForwardRequest { TokenIds = F.Prompt, Positions = Pos, KvCache = null!, Adapter = null, MambaState = s2 },
            ], -1);
            try
            {
                float effect = MaxDiff(cpuAd, cpuBase), e0 = MaxDiff(Copy(outs[0]), cpuAd), e1 = MaxDiff(Copy(outs[1]), cpuBase);
                _out.WriteLine($"mimo={mimo} ForwardBatch: effect {effect:G4}, request 0 (adapter) vs CPU {e0:G3} (bound {AbsTol + EffectFrac * effect:G3}), request 1 (base) vs CPU {e1:G3} (bound {AbsTol:G3})");
                Assert.True(e0 < AbsTol + EffectFrac * effect, "ForwardBatch dropped or mis-applied request 0's adapter");
                Assert.True(e1 < AbsTol, "ForwardBatch leaked request 0's adapter into request 1");
            }
            finally { foreach (var t in outs) t.Dispose(); }
            // A clone (and a CopyTo target) carries the binding: the base model cannot continue a copy of adapter-advanced state (#2164 review).
            using (var clone = s1.Clone())
            {
                _out.WriteLine($"mimo={mimo} clone binding: {clone.AdapterBinding.Owner}");
                Assert.True(clone.AdapterBinding.IsBound);
                Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([1], [F.Prompt.Length], -1, clone, null));
            }
            using (var target = new CudaMamba3StateCache(cfg.Mamba3Config!, F.Layers))
            {
                s1.CopyTo(target);
                Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([1], [F.Prompt.Length], -1, target, other));
            }
            Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([1], [F.Prompt.Length], -1, s1, null));
            Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([1], [F.Prompt.Length], -1, s1, other));
            Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([1], [F.Prompt.Length], -1, s2, ad));
        }
    }
}
