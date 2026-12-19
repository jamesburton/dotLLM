using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Vulkan;
using DotLLM.Tests.Unit.Models.Lfm2Moe;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA LFM2-MoE host (#2210). Build-verified on the dev host (no NVIDIA GPU); run on the RTX 3060 runner. The fixture is the five-layer model of <see cref="VulkanLfm2LoraTests"/>
/// (3 conv, 2 attention, 2 dense FFN, 3 MoE layers of 4 experts / top-2, Q4_0 routed banks). Non-MoE sites have a merged-weights oracle (F32 projections, factors rounded to F16 as the device stores them);
/// router and routed-expert sites compare the adapter EFFECT with the CPU model (Q4_0 banks cannot be merged).
/// </summary>
[Collection(CudaCollection.Name)]
[Trait("Category", "GPU")]
public sealed unsafe class CudaLfm2LoraTests(ITestOutputHelper output) : IDisposable
{
    private readonly List<IDisposable> _owned = [];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-cuda-lfm2-lora-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        foreach (var d in Enumerable.Reverse(_owned)) d.Dispose();
        if (Directory.Exists(_dir)) Directory.Delete(_dir, true);
    }

    private static readonly (string Proj, string Tensor, int In, int Out, int[] Layers)[] SiteTable = VulkanLfm2LoraTests.SiteTable;
    public static IEnumerable<object[]> SiteRank() => SiteTable.SelectMany(s => new[] { 3, 17 }.Select(r => new object[] { s.Proj, r }));
    private static Func<int, string, bool> OnlySite(string proj) => (_, p) => p == proj;

    private LoraAdapter MakeAdapter(int rank, float alpha, Func<int, string, bool> select, int seed = 2210)
    {
        var ad = new LoraAdapter("cuda-lfm2-test", rank, alpha, SiteTable.Select(s => s.Proj).ToArray());
        foreach (var s in SiteTable)
            foreach (int layer in s.Layers)
            {
                if (!select(layer, s.Proj)) continue;
                var rng = new Random(seed + layer * 101 + s.Proj.Sum(c => (int)c) % 997);
                nint a = LoraAdapter.AllocAligned((long)s.Out * rank), b = LoraAdapter.AllocAligned((long)rank * s.In);
                for (int i = 0; i < s.Out * rank; i++) ((float*)a)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
                for (int i = 0; i < rank * s.In; i++) ((float*)b)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
                ad.AddLayerWeights(layer, s.Proj, new LoraLayerWeights(a, b, s.In, s.Out));
            }
        _owned.Add(ad);
        return ad;
    }

    /// <summary>Router (32 -> 4) and/or routed experts on the MoE layers 2, 3, 4.</summary>
    private LoraAdapter MakeMoeAdapter(int rank, float alpha, bool router, string[] expertKinds, int[] experts, int seed = 2210)
    {
        var ad = new LoraAdapter("cuda-lfm2-moe", rank, alpha, ["mlp.gate", "mlp.experts"]);
        foreach (int layer in new[] { 2, 3, 4 })
        {
            void Add(string proj, int inDim, int outDim)
            {
                var rng = new Random(seed + layer * 101 + proj.Sum(c => (int)c) % 997);
                nint af = LoraAdapter.AllocAligned((long)outDim * rank), bf = LoraAdapter.AllocAligned((long)rank * inDim);
                for (int i = 0; i < outDim * rank; i++) ((float*)af)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
                for (int i = 0; i < rank * inDim; i++) ((float*)bf)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
                ad.AddLayerWeights(layer, proj, new LoraLayerWeights(af, bf, inDim, outDim));
            }
            if (router) Add("mlp.gate", 32, 4);
            foreach (int e in experts)
                foreach (string kind in expertKinds)
                    Add($"mlp.experts.{e}.{kind}", kind == "down_proj" ? 64 : 32, kind == "down_proj" ? 32 : 64);
        }
        _owned.Add(ad);
        return ad;
    }

    private static float RoundHalf(float v) => (float)(Half)v;

    private static Func<string, float[], float[]> MergeEdit(LoraAdapter ad)
    {
        float scale = ad.Alpha / ad.Rank;
        return (name, values) =>
        {
            foreach (var s in SiteTable)
                foreach (int layer in s.Layers)
                {
                    if (name != $"blk.{layer}.{s.Tensor}.weight" || ad.GetLayerWeights(layer, s.Proj) is not { } w) continue;
                    float* a = (float*)w.AHandle, b = (float*)w.BHandle;
                    for (int o = 0; o < s.Out; o++)
                        for (int i = 0; i < s.In; i++)
                        {
                            float acc = 0;
                            for (int r = 0; r < ad.Rank; r++) acc += RoundHalf(a[o * ad.Rank + r]) * RoundHalf(b[r * s.In + i] * scale);
                            values[o * s.In + i] += acc;
                        }
                }
            return values;
        };
    }

    private (CudaLfm2MoeTransformerModel Model, Func<int, IKvCache> NewKv, GgufFile Gguf) Load(string name, Func<string, float[], float[]>? edit = null, float bankScale = 0.012f)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "CUDA device unavailable");
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, VulkanLfm2LoraTests.Build(edit, null, bankScale));
        var gguf = GgufFile.Open(path); _owned.Add(gguf);
        var (loaded, cacheFactory) = CudaModelLoader.CreateFromGguf(gguf, VulkanLfm2LoraTests.Config, 0, Path.Combine(AppContext.BaseDirectory, "ptx"));
        var model = Assert.IsType<CudaLfm2MoeTransformerModel>(loaded); _owned.Add(model);
        Assert.True(model.TrySetAllRowLogitsLimit(8));
        model.LoraTmpBf16Override = false;   // the merged oracle and Tol are for the F32 stage-1 tmp (BF16 is the default since #2142)
        return (model, n => cacheFactory(n), gguf);
    }

    private Lfm2MoeTransformerModel LoadCpu(GgufFile gguf)
    {
        var m = Lfm2MoeTransformerModel.LoadFromGguf(gguf, VulkanLfm2LoraTests.Config); _owned.Add(m); return m;
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }
    private static float MaxAbs(float[] a) => a.Max(MathF.Abs);
    private static float MaxDiff(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();
    private static float Tol(float[] reference) => 3e-5f + 5e-5f * MaxAbs(reference);

    /// <summary>
    /// Final logits through the Q4_0 routed-expert layers for an adapter that perturbs many sites at once. The packed Q4_0 expert path quantises its input activations,
    /// so an accumulation-order difference between the hooked and the merged model upstream of a MoE layer can tip one int8 step and move the logits by ~1e-4 (shown on
    /// Vulkan for this fixture in #2198: out_proj seed 23, 4.8e-4 at a logit scale of 1.08, exact at the hooked site and layer). Measured, as there: Tol + 2e-3 * max|logit|.
    /// The single-site oracle keeps the tight <see cref="Tol"/>; the mutants here exceed this bound by 570-880x on the CPU model of the same fixture.
    /// </summary>
    /// <remarks>
    /// Recalibrated from CUDA data: the RTX 3060 run at 4e9c9366 measured the all-sites control at 1.975e-3 against the former 2e-3 slope (93% of the bound), so the slope is
    /// 8e-3, about 4x the measured worst; the mutants measured 1.2 and above, well over 100x this bound.
    /// </remarks>
    private static float QuantTol(float[] reference) => Tol(reference) + 8e-3f * MaxAbs(reference);

    private Dictionary<int, float[]>? _biases;

    /// <summary>A margin-safe MoE adapter (<see cref="Lfm2RouterMargin.Pick"/>): every CPU base and adapted selection gap above the margin, so CUDA and CPU route alike.</summary>
    private LoraAdapter SafeMoeAdapter(Lfm2MoeTransformerModel cpu, float alpha, bool router, string[] kinds, int[] experts, bool decode = false)
        => Lfm2RouterMargin.Pick(seed => MakeMoeAdapter(4, alpha, router, kinds, experts, seed), 2210, cpu,
            _biases ??= Lfm2RouterMargin.Biases(VulkanLfm2LoraTests.Build(), _dir, [2, 3, 4], 4), decode: decode, requireMoved: false, output.WriteLine);

    private static float[] Run(CudaLfm2MoeTransformerModel m, Func<int, IKvCache> newKv, ILoraAdapter? adapter)
    {
        m.ResetSequenceState();
        using var kv = (IDisposable)newKv(16);
        var cache = (IKvCache)kv;
        var p = Rows(((IModel)m).Forward([1, 4, 7], [0, 1, 2], -1, cache, adapter));
        var d = Rows(((IModel)m).Forward([3], [3], -1, cache, adapter));
        return [.. p, .. d];
    }

    [SkippableTheory]
    [MemberData(nameof(SiteRank))]
    public void NonMoeSites_MatchMergedWeights_PrefillAndDecode(string proj, int rank)
    {
        var (model, kv, _) = Load("base.gguf");
        var ad = MakeAdapter(rank, rank * 0.5f, OnlySite(proj));
        var (merged, mkv, _) = Load("merged.gguf", MergeEdit(ad));
        float[] baseline = Run(model, kv, null), runtime = Run(model, kv, ad), expected = Run(merged, mkv, null);
        float effect = MaxDiff(expected, baseline), err = MaxDiff(expected, runtime);
        float tol = IsQuantTipCase(proj, rank) ? QuantTol(expected) : Tol(expected);
        output.WriteLine($"{proj} rank {rank}: effect {effect:E3}, runtime-vs-merged error {err:E3}, tol {tol:E3}");
        Assert.True(effect > 50 * Tol(expected), $"{proj} has no measurable effect");
        Assert.True(err < tol, $"{proj}: runtime vs merged {err:E3} >= {tol:E3}");
        Assert.Equal(baseline, Run(model, kv, null));
    }


    /// <summary>
    /// #2412: the (site, rank) cases whose single-site oracle takes <see cref="QuantTol"/> instead of the tight <see cref="Tol"/>. k_proj rank 17 at the test's seed 2210 sits on a Q4_0 int8 activation
    /// step tip downstream of the hooked site (the packed routed-expert path quantises its input, #2198): measured on ZLUDA over seeds 2210..2233, 23 of 24 seeds agree with the merged model to
    /// 1.8e-7 .. 4.2e-7 and only seed 2210 is off (6.3e-4 on 47 of 192 logits). Every other (site, rank) case keeps the tight bound.
    /// </summary>
    private static bool IsQuantTipCase(string proj, int rank) => proj == "k_proj" && rank == 17;

    /// <summary>
    /// The loosened k_proj rank 17 bound must still fail what the tight one exists to catch: an adapter that is dropped (the runtime run has none) and an adapter applied on the WRONG layer
    /// (merged on one k_proj layer, hooked on another). Both must exceed <see cref="QuantTol"/> by a wide margin, else the loose bound hides a real defect and the case needs a margin-safe seed instead.
    /// </summary>
    [SkippableFact]
    public void KProjRank17_QuantTipBound_StillRejectsADroppedAndAWrongLayerAdapter()
    {
        var (model, kv, _) = Load("base.gguf");
        int[] layers = SiteTable.First(t => t.Proj == "k_proj").Layers;
        Assert.True(layers.Length >= 2, "needs two k_proj layers for the wrong-layer mutant");
        var merged = MakeAdapter(17, 8.5f, (l, p) => p == "k_proj" && l == layers[0]);
        var wrongLayer = MakeAdapter(17, 8.5f, (l, p) => p == "k_proj" && l == layers[1]);
        var (mergedModel, mkv, _) = Load("merged.gguf", MergeEdit(merged));
        float[] expected = Run(mergedModel, mkv, null), baseline = Run(model, kv, null);
        float tol = QuantTol(expected), dropped = MaxDiff(expected, baseline), wrong = MaxDiff(expected, Run(model, kv, wrongLayer)), real = MaxDiff(expected, Run(model, kv, merged));
        output.WriteLine($"QuantTol {tol:E3}: real adapter {real:E3}, dropped {dropped:E3} ({dropped / tol:F0}x), wrong layer {wrong:E3} ({wrong / tol:F0}x)");
        Assert.True(real < tol, $"the real adapter must pass the loose bound ({real:E3} >= {tol:E3})");
        Assert.True(dropped > 4 * tol, $"a dropped adapter ({dropped:E3}) must exceed 4x the loose bound {tol:E3}");
        Assert.True(wrong > 4 * tol, $"a wrong-layer adapter ({wrong:E3}) must exceed 4x the loose bound {tol:E3}");
    }

    public static IEnumerable<object[]> MoeSiteClasses() =>
    [
        ["router", true, new[] { "gate_proj" }, Array.Empty<int>()],
        ["gate", false, new[] { "gate_proj" }, new[] { 1, 3 }],
        ["up", false, new[] { "up_proj" }, new[] { 1, 3 }],
        ["down", false, new[] { "down_proj" }, new[] { 1, 3 }],
        ["all", true, new[] { "gate_proj", "up_proj", "down_proj" }, new[] { 0, 1, 2, 3 }],
    ];

    private float[] CpuEffect(Lfm2MoeTransformerModel cpu, ILoraAdapter ad)
    {
        cpu.ResetSequenceState();
        float[] b = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, null)); cpu.ResetSequenceState();
        float[] a = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        return a.Zip(b, (x, y) => x - y).ToArray();
    }

    private static float[] CudaEffect(CudaLfm2MoeTransformerModel m, Func<int, IKvCache> newKv, ILoraAdapter ad, Action? beforeAdapted = null)
    {
        m.ResetSequenceState();
        using var kv1 = (IDisposable)newKv(16);
        float[] b = Rows(((IModel)m).Forward([1, 4, 7], [0, 1, 2], -1, (IKvCache)kv1, null));
        beforeAdapted?.Invoke();
        m.ResetSequenceState();
        using var kv2 = (IDisposable)newKv(16);
        float[] a = Rows(((IModel)m).Forward([1, 4, 7], [0, 1, 2], -1, (IKvCache)kv2, ad));
        return a.Zip(b, (x, y) => x - y).ToArray();
    }

    /// <summary>#2228: <c>DOTLLM_LORA_TMP=q8_0</c> is Qwen4-Exp only; on LFM2-MoE it is ignored (BF16, one-time warning): no throw, no q8_0, same logits as the default.</summary>
    [SkippableFact]
    public void Env_Q8_0_IsIgnored_OnLfm2Moe()
    {
        var (model, kv, gguf) = Load("base.gguf");
        model.LoraTmpBf16Override = null;   // follow the environment (Load pins F32 for the merged oracle)
        var cpu = LoadCpu(gguf);
        var ad = SafeMoeAdapter(cpu, 6f, true, ["gate_proj", "up_proj", "down_proj"], [0, 1, 2, 3]);
        float[] defaultRun = CudaEffect(model, kv, ad);
        var ad2 = SafeMoeAdapter(cpu, 6f, true, ["gate_proj", "up_proj", "down_proj"], [0, 1, 2, 3]);   // a new adapter object: a new hook, which reads the environment
        float[] q8Run;
        using (new LoraTmpEnvScope("q8_0")) q8Run = CudaEffect(model, kv, ad2);
        var hook = model.StagedLoraHook!;
        Assert.False(hook.AllowQ8Tmp);
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Bf16, hook.StorageEffective);
        Assert.True(hook.AppliedSites > 0);
        Assert.Equal(1, CudaMoeLoraHook.Q8IgnoredWarnings);
        Assert.True(q8Run.All(float.IsFinite));
        Assert.Equal(defaultRun, q8Run);
    }

    [SkippableTheory]
    [MemberData(nameof(MoeSiteClasses))]
    public void RouterAndRoutedExperts_EffectMatchesTheCpuModel(string label, bool router, string[] kinds, int[] experts)
    {
        var (model, kv, gguf) = Load("base.gguf");
        var cpu = LoadCpu(gguf);
        var ad = SafeMoeAdapter(cpu, 6f, router, kinds, experts);
        float[] cuda = CudaEffect(model, kv, ad), cpuEffect = CpuEffect(cpu, ad);
        float err = MaxDiff(cuda, cpuEffect), scale = MaxAbs(cpuEffect);
        output.WriteLine($"{label}: effect scale {scale:E3}, cuda-vs-cpu effect error {err:E3} ({err / scale:P2}), applied sites {model.StagedLoraHook?.AppliedSites}");
        Assert.True(scale > 1e-2f, $"cpu effect scale {scale:E3} is not > 1e-2");
        Assert.True(err < 0.03f * scale + 1e-3f, $"{label}: effect error {err:E3} vs scale {scale:E3}");
        Assert.True(model.StagedLoraHook!.AppliedSites > 0, "the hooks never ran");
    }

    /// <summary>Cached prefill (3 rows) then one decode token (fresh KV and state), base and adapted: the adapter effect over all four rows, CUDA.</summary>
    private static float[] CudaCachedEffect(CudaLfm2MoeTransformerModel m, Func<int, IKvCache> newKv, ILoraAdapter ad)
        => Run(m, newKv, ad).Zip(Run(m, newKv, null), (a, b) => a - b).ToArray();

    private float[] CpuCachedEffect(Lfm2MoeTransformerModel cpu, ILoraAdapter ad)
    {
        float[] CpuRun(ILoraAdapter? a)
        {
            cpu.ResetSequenceState();
            using var kv = new DotLLM.Engine.KvCache.SimpleKvCache(cpu.AttentionLayerCount, 2, 8, 32);
            var p = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, kv, a));
            var d = Rows(((IModel)cpu).Forward([3], [3], -1, kv, a));
            return [.. p, .. d];
        }
        return CpuRun(ad).Zip(CpuRun(null), (a, b) => a - b).ToArray();
    }

    /// <summary>
    /// Router and routed-expert LoRA through a cached DECODE step (seqLen 1 on a filled KV and conv state, the single-token MoE routes), not only the uncached prefill (#2212, the
    /// CUDA twin of the Vulkan test of the same name): the CUDA effect over the prefill rows and the decode row follows the CPU model's. Margin-safe adapters over prefill and decode.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(MoeSiteClasses))]
    public void Decode_RouterAndRoutedExperts_EffectMatchesTheCpuModel(string label, bool router, string[] kinds, int[] experts)
    {
        var (model, kv, gguf) = Load("base.gguf");
        var cpu = LoadCpu(gguf);
        var ad = SafeMoeAdapter(cpu, 6f, router, kinds, experts, decode: true);
        float[] cuda = CudaCachedEffect(model, kv, ad), cpuEffect = CpuCachedEffect(cpu, ad);
        float err = MaxDiff(cuda, cpuEffect), scale = MaxAbs(cpuEffect), bound = 0.03f * scale + 1e-3f;
        float decodeErr = MaxDiff(cuda[^48..], cpuEffect[^48..]), decodeScale = MaxAbs(cpuEffect[^48..]);
        output.WriteLine($"{label} (prefill + decode): effect scale {scale:E3}, cuda-vs-cpu error {err:E3}, bound {bound:E3}; decode row alone: effect {decodeScale:E3}, error {decodeErr:E3}");
        Assert.True(decodeScale > 1e-3f, $"{label}: the adapter has no measurable effect on the decode row ({decodeScale:E3})");
        Assert.True(err < bound, $"{label}: prefill + decode effect error {err:E3} >= bound {bound:E3} (decode row {decodeErr:E3})");
    }

    /// <summary>The F16 block scale of the large-activation fixture (<see cref="VulkanLfm2LoraTests.Build"/>): measured on the CPU model, the packed-down guard's factors are 2^1 on 12, 2^2 on 11 and 2^3 on 1 of the 24 (layer, token, expert) rows of the cached run.</summary>
    private const float LargeBankScale = 1f;

    /// <summary>
    /// The packed-Q4_0 down rescale (#2210). Rows whose SwiGLU max passes 1024 are divided by 2^k before the packed down GEMM and the output multiplied back; the down LoRA delta reads the
    /// divided rows, so it must join BEFORE the multiply back. The standard fixture never passes 1024, so this uses the large-activation fixture. Precondition (read back from the device):
    /// rows with k >= 2 reach the guard during the ADAPTER forward. Control: the real order matches the CPU model's effect. Mutant (<see cref="CudaMoeFfn.DownDeltaAfterRescaleMutant"/>,
    /// the old order): the delta of a k-row is too small by 2^k, so the error must exceed 3x the bound.
    /// </summary>
    [SkippableFact]
    public void DownDelta_OnRescaledRows_MatchesTheCpuModel_AndTheOldOrderFails()
    {
        var (model, kv, gguf) = Load("big.gguf", bankScale: LargeBankScale);
        var cpu = LoadCpu(gguf);
        var ad = SafeMoeAdapter(cpu, 6f, false, ["down_proj"], [0, 1, 2, 3]);
        float[] cpuEffect = CpuEffect(cpu, ad);
        float tol = 0.03f * MaxAbs(cpuEffect) + 1e-3f;
        Assert.True(MaxAbs(cpuEffect) > 1e-2f, $"cpu effect scale {MaxAbs(cpuEffect):E3} is not > 1e-2");
        var factors = new List<float>();
        CudaMoeFfn.DownRowScaleTap = f => { lock (factors) factors.AddRange(f); };
        float control, mutant;
        try
        {
            control = MaxDiff(CudaEffect(model, kv, ad, beforeAdapted: factors.Clear), cpuEffect);
            string hist = string.Join(" ", factors.GroupBy(f => f).OrderBy(g => g.Key).Select(g => $"2^{(int)MathF.Round(MathF.Log2(g.Key))}:{g.Count()}"));
            output.WriteLine($"rescale factors read back during the adapter forward: {hist}");
            Assert.True(factors.Count(f => f >= 4f) >= 1, $"no row reached k >= 2 in the adapter forward (factors: {hist}); the fixture cannot see the down-delta order");
            CudaMoeFfn.DownDeltaAfterRescaleMutant = true;
            mutant = MaxDiff(CudaEffect(model, kv, ad), cpuEffect);
        }
        finally { CudaMoeFfn.DownRowScaleTap = null; CudaMoeFfn.DownDeltaAfterRescaleMutant = false; }
        output.WriteLine($"down delta on rescaled rows: control error {control:E3}, old-order mutant error {mutant:E3}, bound {tol:E3}, cpu effect scale {MaxAbs(cpuEffect):E3}");
        Assert.True(control < tol, $"control (delta before the multiply back) cuda-vs-cpu effect error {control:E3} >= bound {tol:E3}");
        Assert.True(mutant > 3 * tol, $"the old order survived: error {mutant:E3} is not > 3 x bound {tol:E3} (control {control:E3})");
    }

    /// <summary>
    /// Control seed sweep (#2212): the all-sites control of <see cref="NonMoeMutants_MustFailTheMergedOracle"/> over several adapter seeds (2210, the default; 23, the seed that was worst on Vulkan #2198;
    /// and four more). Every control must stay under <see cref="QuantTol"/> and every <c>SkipNonExpert</c> mutant above ten times it. Prints each seed's error as a fraction of the bound and the worst, so the
    /// bound's headroom over the measured worst case is on record.
    /// </summary>
    [SkippableFact]
    public void AllSitesControl_StaysUnderTheBound_AcrossSeeds()
    {
        var (model, kv, _) = Load("base.gguf");
        var lines = new List<string>();
        var bad = new List<string>();
        float worstRatio = 0;
        foreach (int seed in new[] { 2210, 23, 37, 101, 777, 2204 })
        {
            var ad = MakeAdapter(5, 7.5f, (_, _) => true, seed: seed);
            var (merged, mkv, _) = Load($"merged-{seed}.gguf", MergeEdit(ad));
            float[] expected = Run(merged, mkv, null);
            float bound = QuantTol(expected);
            model.LoraMutation = CudaMoeLoraHook.Mutant.None;
            float control = MaxDiff(expected, Run(model, kv, ad));
            model.LoraMutation = CudaMoeLoraHook.Mutant.SkipNonExpert;
            float mutant = MaxDiff(expected, Run(model, kv, ad));
            model.LoraMutation = CudaMoeLoraHook.Mutant.None;
            worstRatio = MathF.Max(worstRatio, control / bound);
            lines.Add($"seed {seed}: control {control:E3} = {control / bound:P1} of bound {bound:E3} (exact tier {Tol(expected):E3}); SkipNonExpert mutant {mutant:E3} = {mutant / bound:F0}x bound");
            if (!(control < bound)) bad.Add($"seed {seed}: control {control:E3} >= bound {bound:E3}");
            if (!(mutant > 10 * bound)) bad.Add($"seed {seed}: mutant {mutant:E3} not > 10 x bound {bound:E3}");
        }
        foreach (var l in lines) output.WriteLine(l);
        output.WriteLine($"worst control over {lines.Count} seeds: {worstRatio:P1} of the bound (headroom {1 / worstRatio:F1}x)");
        Assert.True(bad.Count == 0, string.Join("; ", bad) + " | " + string.Join(" | ", lines));
    }

    [SkippableFact]
    public void ZeroScaleAndNullAdapters_AreBitIdenticalToBase_AndSwitchingIsIsolated()
    {
        var (model, kv, _) = Load("base.gguf");
        float[] baseline = Run(model, kv, null);
        Assert.Equal(baseline, Run(model, kv, MakeAdapter(6, 0f, (_, _) => true)));                                    // hook returns early at scale 0: y untouched
        Assert.Equal(baseline, Run(model, kv, MakeMoeAdapter(4, 0f, true, ["gate_proj", "up_proj", "down_proj"], [0, 1, 2, 3])));
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1); var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        float[] ra = Run(model, kv, a), rb = Run(model, kv, b);
        Assert.True(MaxDiff(ra, rb) > 1e-3f && MaxDiff(ra, baseline) > 1e-3f, $"adapters must differ from each other ({MaxDiff(ra, rb):E3}) and from base ({MaxDiff(ra, baseline):E3}) by > 1e-3");
        Assert.Equal(ra, Run(model, kv, a));
        Assert.Equal(baseline, Run(model, kv, null));
    }

    [SkippableFact]
    public void StateAndKvAreNeverSharedAcrossAdaptersOrBase()
    {
        var (model, newKv, _) = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1); var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        float[] oneShot = Run(model, newKv, a);
        model.ResetSequenceState();
        using (var kv = (IDisposable)newKv(16))
        {
            var cache = (IKvCache)kv;
            Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, cache, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, cache, a));
            Rows(((IModel)model).Forward([3], [3], -1, cache, null));
        }
        model.ResetSequenceState();
        using (var kv = (IDisposable)newKv(16))
        {
            var cache = (IKvCache)kv;
            Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, cache, a));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, cache, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, cache, b));
            Assert.Equal(oneShot.Skip(3 * 48).ToArray(), Rows(((IModel)model).Forward([3], [3], -1, cache, a)));
        }
    }

    [SkippableFact]
    public void ForwardBatch_CarriesTheAdapter()
    {
        var (model, newKv, _) = Load("base.gguf");
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        float[] viaForward = Run(model, newKv, ad);
        model.ResetSequenceState();
        using var kv = (IDisposable)newKv(16);
        var r = model.ForwardBatch([new() { TokenIds = new[] { 1, 4, 7 }, Positions = new[] { 0, 1, 2 }, KvCache = (IKvCache)kv, Adapter = ad }], -1);
        Assert.Equal(viaForward.Take(3 * 48).ToArray(), Rows(r[0]));
    }

    [SkippableTheory]
    [InlineData("SkipNonExpert")]
    [InlineData("SkipRouter")]
    [InlineData("WrongExpert")]
    [InlineData("DropScale")]
    [InlineData("SwapLayers")]
    public void Mutants_MustFailTheOracle(string mutantName)
    {
        var (model, kv, gguf) = Load("base.gguf");
        var cpu = LoadCpu(gguf);
        var ad = SafeMoeAdapter(cpu, 6f, true, ["gate_proj", "up_proj", "down_proj"], [0, 1, 2, 3]);
        float[] cpuEffect = CpuEffect(cpu, ad);
        float tol = 0.03f * MaxAbs(cpuEffect) + 1e-3f;
        float control = MaxDiff(CudaEffect(model, kv, ad), cpuEffect);
        Assert.True(control < tol, $"control (real implementation) cuda-vs-cpu effect error {control:E3} >= tolerance {tol:E3}");
        if (mutantName == "SwapLayers") model.LoraSwapLayersMutant = true; else model.LoraMutation = Enum.Parse<CudaMoeLoraHook.Mutant>(mutantName);
        float err = MaxDiff(CudaEffect(model, kv, ad), cpuEffect);
        output.WriteLine($"{mutantName}: error {err:E3} vs tolerance {tol:E3}");
        Assert.True(err > 3 * tol, $"mutant {mutantName} survived: error {err:E3}");
    }

    [SkippableTheory]
    [InlineData("SkipNonExpert")]
    [InlineData("SwapLayers")]
    public void NonMoeMutants_MustFailTheMergedOracle(string mutantName)
    {
        var (model, kv, _) = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var (merged, mkv, _) = Load("merged.gguf", MergeEdit(ad));
        float[] expected = Run(merged, mkv, null);
        float bound = QuantTol(expected);
        float control = MaxDiff(expected, Run(model, kv, ad));
        output.WriteLine($"control (real implementation): error {control:E3} vs bound {bound:E3} (exact tier {Tol(expected):E3}, logit scale {MaxAbs(expected):E3})");
        Assert.True(control < bound, $"control (real implementation, every non-MoE site at once) runtime vs merged {control:E3} >= bound {bound:E3} (exact tier {Tol(expected):E3})");
        if (mutantName == "SwapLayers") model.LoraSwapLayersMutant = true; else model.LoraMutation = Enum.Parse<CudaMoeLoraHook.Mutant>(mutantName);
        float err = MaxDiff(expected, Run(model, kv, ad));
        output.WriteLine($"{mutantName}: error {err:E3} vs bound {bound:E3} (control {control:E3})");
        Assert.True(err > 10 * bound, $"mutant {mutantName} survived: runtime vs merged {err:E3} is not > 10 x bound {bound:E3} (control {control:E3})");
    }

    [SkippableFact]
    public void OwnershipGuardMutant_LetsTheDefectThrough()
    {
        var (model, newKv, _) = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true);
        model.LoraOwnershipGuardDisabled = true;
        model.ResetSequenceState();
        using var kv = (IDisposable)newKv(16);
        Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, (IKvCache)kv, null));
        Assert.Null(Record.Exception(() => ((IModel)model).Forward([3], [3], -1, (IKvCache)kv, a)));
    }

    [SkippableFact]
    public void Admission_RefusesBeforeAnyStateChange()
    {
        var (model, kv, _) = Load("base.gguf");
        float[] baseline = Run(model, kv, null);
        LoraAdapter One(int layer, string proj, int inDim, int outDim)
        {
            var ad = new LoraAdapter("bad", 2, 2f, [proj]);
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * 2), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
            _owned.Add(ad);
            return ad;
        }
        foreach (var ad in new[] { One(0, "q_proj", 32, 32), One(0, "mlp.gate", 32, 4), One(2, "mlp.experts.9.gate_proj", 32, 64), One(0, "mlp.experts.1.gate_proj", 32, 64), One(2, "mlp.gate", 32, 3), One(1, "in_proj", 32, 96) })
        {
            Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(ad));
            Assert.Throws<LoraNotSupportedException>(() => ((IModel)model).Forward([1], [0], -1, null, ad));
        }
        Assert.Equal(baseline, Run(model, kv, null));
        Assert.True(model.SupportsRuntimeLora);
    }

    [SkippableFact]
    public void RankAbove32_IsAppliedNotRefused()
    {
        var (model, kv, _) = Load("base.gguf");
        var (merged, mkv, _) = Load("merged.gguf", MergeEdit(MakeAdapter(40, 20f, OnlySite("q_proj"))));
        var ad = MakeAdapter(40, 20f, OnlySite("q_proj"));
        float[] expected = Run(merged, mkv, null), runtime = Run(model, kv, ad);
        Assert.True(MaxDiff(expected, runtime) < Tol(expected), $"runtime vs merged {MaxDiff(expected, runtime):E3} >= {Tol(expected):E3}");
    }
}
