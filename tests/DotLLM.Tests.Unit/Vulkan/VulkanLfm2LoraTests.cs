using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan LFM2 / LFM2.5-MoE model, non-MoE sites (#2167, epic #2143). The fixture is the synthetic 3-layer model of
/// <see cref="VulkanLfm2PackedParityTests"/>, extended to five layers so every site kind occurs twice or more (a cross-layer mix-up is visible): 0 = short-conv + dense FFN, 1 = attention + dense FFN, 2 = short-conv + MoE, 3 = attention + MoE, 4 = short-conv + MoE.
/// Projections are F32 (oracle arms) or Q4_0 / Q8_0 (the packed-base arm); routed banks are Q4_0.
/// Oracle: the same adapter MERGED into the F32 projection weights of an identical Vulkan model (factors rounded to F16 exactly as the device stores them, so only accumulation order differs).
/// </summary>
[Collection("VulkanKernels")]
[Trait("Category", "GPU")]
public sealed unsafe class VulkanLfm2LoraTests(ITestOutputHelper output) : IDisposable
{
    private readonly List<IDisposable> _owned = [];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-vk-lfm2-lora-" + Guid.NewGuid().ToString("N"));
    private string? _spvDir;
    private VulkanDevice? _device;

    public void Dispose()
    {
        foreach (var d in Enumerable.Reverse(_owned)) d.Dispose();
        _device?.Dispose();
        if (Directory.Exists(_dir)) Directory.Delete(_dir, true);
    }

    // proj -> (GGUF tensor, in, out, layers that have it)
    internal static readonly (string Proj, string Tensor, int In, int Out, int[] Layers)[] SiteTable =
    [
        ("in_proj", "shortconv.in_proj", 32, 96, [0, 2, 4]),
        ("out_proj", "shortconv.out_proj", 32, 32, [0, 2, 4]),
        ("q_proj", "attn_q", 32, 32, [1, 3]),
        ("k_proj", "attn_k", 32, 16, [1, 3]),
        ("v_proj", "attn_v", 32, 16, [1, 3]),
        ("o_proj", "attn_output", 32, 32, [1, 3]),
        ("gate_proj", "ffn_gate", 32, 64, [0, 1]),
        ("up_proj", "ffn_up", 32, 64, [0, 1]),
        ("down_proj", "ffn_down", 64, 32, [0, 1]),
    ];

    public static IEnumerable<object[]> SiteRank()
        => SiteTable.SelectMany(s => new[] { 3, 17 }.Select(r => new object[] { s.Proj, r }));

    private static Func<int, string, bool> OnlySite(string proj) => (_, p) => p == proj;

    /// <summary>One F16-exact adapter: for each selected site, factors from a seeded RNG; <paramref name="alpha"/> / rank is the runtime scale.</summary>
    private LoraAdapter MakeAdapter(int rank, float alpha, Func<int, string, bool> select, int seed = 2167)
    {
        var ad = new LoraAdapter("vk-lfm2-test", rank, alpha, SiteTable.Select(s => s.Proj).ToArray());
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

    private static float RoundHalf(float v) => (float)(Half)v;

    /// <summary>The merged-weights edit: W += sum_r A16[o,r] * Half(B[r,i] * alpha/rank) for every adapted site (exactly the factors the device holds).</summary>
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

    internal static ModelConfig Config => new()
    {
        Architecture = Architecture.Lfm2Moe, HiddenSize = 32, VocabSize = 48, IntermediateSize = 64,
        NumLayers = 5, NumAttentionHeads = 4, NumKvHeads = 2, HeadDim = 8, MaxSequenceLength = 32,
        ShortConvCacheLength = 3,
        HybridLayout = new()
        {
            LayerKind = [HybridLayerKind.ShortConv, HybridLayerKind.Attention, HybridLayerKind.ShortConv, HybridLayerKind.Attention, HybridLayerKind.ShortConv],
            HeadCountKv = [0, 2, 0, 2, 0], FeedForwardLength = [64, 64, 0, 0, 0],
        },
        Moe = new() { NumExperts = 4, NumExpertsPerTok = 2, MoeIntermediateSize = 64, MlpOnlyLayers = [0, 1], SigmoidGating = true, NormTopKProb = true, NormalizeExpertWeights = true, HasSelectionBias = true },
    };

    /// <summary>The PackedParity fixture with F32 projections, Q4_0 routed banks, and an optional edit of the F32 tensors (rng consumption is identical with or without the edit).</summary>
    internal static byte[] Build(Func<string, float[], float[]>? edit = null, QuantizationType? projQuant = null)
    {
        var w = new GgufWriter();
        var rng = new Random(1030);
        void Add(string name, int[] shape, bool norm = false)
        {
            int n = shape.Aggregate(1, (x, y) => x * y);
            if (projQuant is { } pq && edit is null && shape.Length == 2 && !name.Contains("embd") && !name.Contains("conv.weight") && !name.Contains("gate_inp"))
            {
                int blockBytes = pq == QuantizationType.Q4_0 ? 18 : 34, blocks = n / 32;
                byte[] q = new byte[blocks * blockBytes];
                rng.NextBytes(q);
                for (int i = 0; i < blocks; i++) BitConverter.TryWriteBytes(q.AsSpan(i * blockBytes, 2), BitConverter.HalfToInt16Bits((Half)(pq == QuantizationType.Q4_0 ? 0.012f : 0.0015f)));
                w.AddTensor(name, shape, (uint)pq, q);
                return;
            }
            float[] values = Enumerable.Range(0, n).Select(_ => norm ? 1f : (float)(rng.NextDouble() * 2 - 1) * 0.12f).ToArray();
            if (edit is not null) values = edit(name, values);
            w.AddTensor(name, shape, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
        }
        void Bank(string name, int[] shape)
        {
            int blocks = shape.Aggregate(1, (x, y) => x * y) / 32;
            byte[] bytes = new byte[blocks * 18];
            rng.NextBytes(bytes);
            for (int i = 0; i < blocks; i++) BitConverter.TryWriteBytes(bytes.AsSpan(i * 18, 2), BitConverter.HalfToInt16Bits((Half)0.012f));
            w.AddTensor(name, shape, (uint)QuantizationType.Q4_0, bytes);
        }
        Add("token_embd.weight", [32, 48]); Add("token_embd_norm.weight", [32], true);
        for (int l = 0; l < 5; l++)
        {
            string p = $"blk.{l}.";
            Add(p + "attn_norm.weight", [32], true); Add(p + "ffn_norm.weight", [32], true);
            if (l % 2 == 0) { Add(p + "shortconv.in_proj.weight", [32, 96]); Add(p + "shortconv.out_proj.weight", [32, 32]); Add(p + "shortconv.conv.weight", [3, 32]); }
            else { Add(p + "attn_q.weight", [32, 32]); Add(p + "attn_k.weight", [32, 16]); Add(p + "attn_v.weight", [32, 16]); Add(p + "attn_output.weight", [32, 32]); Add(p + "attn_q_norm.weight", [8], true); Add(p + "attn_k_norm.weight", [8], true); }
            if (l <= 1) { Add(p + "ffn_gate.weight", [32, 64]); Add(p + "ffn_up.weight", [32, 64]); Add(p + "ffn_down.weight", [64, 32]); }
            else { Add(p + "ffn_gate_inp.weight", [32, 4]); Add(p + "exp_probs_b.bias", [4]); Bank(p + "ffn_gate_exps.weight", [32, 64, 4]); Bank(p + "ffn_up_exps.weight", [32, 64, 4]); Bank(p + "ffn_down_exps.weight", [64, 32, 4]); }
        }
        return w.Build();
    }

    private VulkanLfm2MoeTransformerModel Load(string name, Func<string, float[], float[]>? edit = null, QuantizationType? projQuant = null)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        _spvDir = spvDir;
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, Build(edit, projQuant));
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        _device ??= VulkanDevice.Create();
        var (loaded, _) = VulkanModelLoader.CreateFromGguf(_device, gguf, Config, spvDir);
        var model = Assert.IsType<VulkanLfm2MoeTransformerModel>(loaded);
        Assert.True(model.TrySetAllRowLogitsLimit(3));
        _owned.Add(model);
        return model;
    }

    private Lfm2MoeTransformerModel LoadCpu(string name, QuantizationType? projQuant = null)
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, Build(null, projQuant));
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        var m = Lfm2MoeTransformerModel.LoadFromGguf(gguf, Config);
        _owned.Add(m);
        return m;
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    /// <summary>Cached prefill (3 rows) then one decode token, on a fresh KV cache and a reset state; all logits concatenated.</summary>
    private static float[] Run(VulkanLfm2MoeTransformerModel m, ILoraAdapter? adapter)
    {
        m.ResetSequenceState();
        using var kv = m.CreateKvCache(16);
        var p = Rows(((IModel)m).Forward([1, 4, 7], [0, 1, 2], -1, kv, adapter));
        var d = Rows(((IModel)m).Forward([3], [3], -1, kv, adapter));
        return [.. p, .. d];
    }

    private static float MaxAbs(float[] a) => a.Max(MathF.Abs);
    private static float MaxDiff(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();

    // Tolerance from measured error: runtime delta (F16 factors, F32 accumulate) vs the merged F32 weight differ only by accumulation order (~1e-6 relative of the logit scale)
    // plus the Q4_0 / q8_1 activation-quantisation tier that is identical on both sides; the mutants below are >100x this bound.
    private static float Tol(float[] reference) => 2e-5f + 4e-5f * MaxAbs(reference);

    [SkippableTheory]
    [MemberData(nameof(SiteRank))]
    public void RuntimeMatchesMergedWeights_PrefillAndDecode(string proj, int rank)
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(rank, rank * 0.5f, OnlySite(proj));
        var merged = Load("merged.gguf", MergeEdit(ad));
        float[] baseline = Run(model, null);
        float[] runtime = Run(model, ad);
        float[] expected = Run(merged, null);
        float effect = MaxDiff(expected, baseline), err = MaxDiff(expected, runtime);
        output.WriteLine($"{proj} rank {rank}: adapter effect {effect:E3}, runtime-vs-merged error {err:E3}, tol {Tol(expected):E3}, scale {MaxAbs(expected):E3}");
        Assert.True(effect > 100 * Tol(expected), $"{proj} has no measurable effect ({effect:E3}); the oracle could not fail");
        Assert.True(err < Tol(expected), $"{proj}: runtime vs merged {err:E3} >= {Tol(expected):E3}");
        Assert.Equal(baseline, Run(model, null));   // the adapter left nothing behind
    }

    [SkippableFact]
    public void AllSitesTogether_MatchMerged_AndHooksRan()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var merged = Load("merged.gguf", MergeEdit(ad));
        float[] baseline = Run(model, null), expected = Run(merged, null);
        long before = model.LoraSiteDispatches;
        float[] runtime = Run(model, ad);
        long dispatches = model.LoraSiteDispatches - before;
        float err = MaxDiff(expected, runtime);
        output.WriteLine($"all sites: effect {MaxDiff(expected, baseline):E3}, error {err:E3}, tol {Tol(expected):E3}, site dispatches {dispatches}");
        Assert.Equal(2 * (3 * 2 + 2 * 4 + 2 * 3), dispatches);   // prefill + decode: 3 conv layers x 2 + 2 attention layers x 4 + 2 dense layers x 3
        Assert.True(err < Tol(expected), $"error {err:E3}");
    }

    [SkippableFact]
    public void AdapterEffectMatchesTheCpuModel()
    {
        var vk = Load("base.gguf");
        var cpu = LoadCpu("cpu.gguf");
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        // Uncached on both sides: the CPU model and the Vulkan model agree on the base to the Q4_0 tier; the ADAPTER effect must agree much more tightly.
        Rows2(vk, null, out float[] vkBase); Rows2(vk, ad, out float[] vkAd);
        float[] cpuBase = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, null)); cpu.ResetSequenceState();
        float[] cpuAd = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        float[] vkEffect = vkAd.Zip(vkBase, (a, b) => a - b).ToArray(), cpuEffect = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray();
        float err = MaxDiff(vkEffect, cpuEffect);
        output.WriteLine($"effect scale {MaxAbs(cpuEffect):E3}, vulkan-vs-cpu effect error {err:E3}, base vulkan-vs-cpu {MaxDiff(vkBase, cpuBase):E3}");
        Assert.True(MaxAbs(cpuEffect) > 1e-3f);
        Assert.True(err < 0.02f * MaxAbs(cpuEffect) + 1e-4f, $"effect error {err:E3} vs scale {MaxAbs(cpuEffect):E3}");

        static void Rows2(VulkanLfm2MoeTransformerModel m, ILoraAdapter? a, out float[] r)
        {
            m.ResetSequenceState();
            r = Rows(((IModel)m).Forward([1, 4, 7], [0, 1, 2], -1, null, a));
        }
    }

    [SkippableFact]
    public void NullAndZeroScaleAdaptersAreBitIdenticalToBase()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        var zero = MakeAdapter(6, 0f, (_, _) => true);
        float[] withZero = Run(model, zero);
        Assert.Equal(baseline, withZero);   // alpha 0 folds into B: the delta is exactly +0
        Assert.Equal(baseline, Run(model, null));
        // A non-zero adapter then base again: bit-identical to the first base run (no residue in scratch, tmp or descriptor caches).
        var live = MakeAdapter(6, 9f, (_, _) => true, seed: 99);
        Assert.NotEqual(baseline, Run(model, live));
        Assert.Equal(baseline, Run(model, null));
    }

    [SkippableFact]
    public void SwitchingAdaptersIsStableAndIsolated()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        float[] ra = Run(model, a), rb = Run(model, b), baseline = Run(model, null);
        Assert.True(MaxDiff(ra, rb) > 1e-3f && MaxDiff(ra, baseline) > 1e-3f);
        Assert.Equal(ra, Run(model, a));
        Assert.Equal(rb, Run(model, b));
        Assert.Equal(baseline, Run(model, null));
    }

    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        float[] withAd = Rows(((IModel)model).Forward([1, 4], [0, 1], -1, null, ad));
        float[] baseline = Rows(((IModel)model).Forward([1, 4], [0, 1], -1, null, null));
        using var s1 = model.CreateSequenceState(); using var s2 = model.CreateSequenceState();
        using var kv1 = model.CreateKvCache(8); using var kv2 = model.CreateKvCache(8);
        var rows = model.ForwardBatch(
        [
            new() { TokenIds = new[] { 1, 4 }, Positions = new[] { 0, 1 }, KvCache = kv1, SsmState = (ISsmState)s1!, Adapter = ad },
            new() { TokenIds = new[] { 1, 4 }, Positions = new[] { 0, 1 }, KvCache = kv2, SsmState = (ISsmState)s2! },
        ], -1);
        float[] r0 = Rows(rows[0]), r1 = Rows(rows[1]);
        Assert.True(MaxDiff(withAd, r0) < 1e-3f);
        Assert.True(MaxDiff(baseline, r1) < 1e-3f);
        Assert.True(MaxDiff(r0, r1) > 1e-3f);
    }

    [SkippableFact]
    public void StateAndKvAreNeverSharedAcrossAdaptersOrBase()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        // Same adapter continues fine and equals the one-shot run.
        float[] oneShot = Run(model, a);
        // base prefill, then continue under an adapter: refused (state and KV hold base history).
        model.ResetSequenceState();
        using (var kv = model.CreateKvCache(16))
        {
            Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, kv, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, kv, a));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, kv, b));
            // ... and the base continuation still works after the refusal (nothing was advanced).
            Rows(((IModel)model).Forward([3], [3], -1, kv, null));
        }
        // adapter prefill, then continue under base / another adapter: refused.
        model.ResetSequenceState();
        using (var kv = model.CreateKvCache(16))
        {
            Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, kv, a));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, kv, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, kv, b));
            Assert.Equal(oneShot.Skip(3 * 48).ToArray(), Rows(((IModel)model).Forward([3], [3], -1, kv, a)));
        }
        // A caller-threaded state is guarded the same way, independently of the KV cache.
        using (var s = model.CreateSequenceState()!)
        {
            var ss = (ISsmState)s;
            using var kv = model.CreateKvCache(16);
            Rows(model.ForwardBatch([new() { TokenIds = new[] { 1, 4, 7 }, Positions = new[] { 0, 1, 2 }, KvCache = kv, SsmState = ss, Adapter = a }], -1)[0]);
            using var freshKv = model.CreateKvCache(16);   // a fresh KV isolates the state guard
            Assert.Throws<LoraStateConflictException>(() => model.ForwardBatch([new() { TokenIds = new[] { 3 }, Positions = new[] { 3 }, KvCache = freshKv, SsmState = ss, Adapter = b }], -1));
            // A new sequence (position 0) under another adapter drops the stale history and equals a run on a fresh state.
            using var kv2 = model.CreateKvCache(16);
            float[] restarted = Rows(model.ForwardBatch([new() { TokenIds = new[] { 1, 4, 7 }, Positions = new[] { 0, 1, 2 }, KvCache = kv2, SsmState = ss, Adapter = b }], -1)[0]);
            using var s3 = model.CreateSequenceState()!; using var kv3 = model.CreateKvCache(16);
            float[] fresh = Rows(model.ForwardBatch([new() { TokenIds = new[] { 1, 4, 7 }, Positions = new[] { 0, 1, 2 }, KvCache = kv3, SsmState = (ISsmState)s3, Adapter = b }], -1)[0]);
            Assert.Equal(fresh, restarted);
        }
    }

    [SkippableFact]
    public void StateGuardMutant_IsDetected()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true);
        model.LoraMut = VulkanLfm2MoeTransformerModel.LoraMutantVk.NoStateGuard;
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(16);
        Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, kv, null));
        // With the guard removed the base history is silently continued under the adapter: the very defect the real guard refuses.
        var ex = Record.Exception(() => ((IModel)model).Forward([3], [3], -1, kv, a));
        Assert.Null(ex);
    }

    [SkippableTheory]
    [InlineData("SkipConv")]
    [InlineData("SkipAttention")]
    [InlineData("SkipDense")]
    [InlineData("WrongLayer")]
    public void Mutants_MustFailTheMergedOracle(string mutantName)
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var merged = Load("merged.gguf", MergeEdit(ad));
        float[] expected = Run(merged, null);
        Assert.True(MaxDiff(expected, Run(model, ad)) < Tol(expected));   // control: the real implementation passes
        var mutant = Enum.Parse<VulkanLfm2MoeTransformerModel.LoraMutantVk>(mutantName);
        model.LoraMut = mutant;
        float err = MaxDiff(expected, Run(model, ad));
        output.WriteLine($"{mutant}: error {err:E3} vs tol {Tol(expected):E3}");
        Assert.True(err > 10 * Tol(expected), $"mutant {mutant} survived: error {err:E3}");
    }

    /// <summary>
    /// Per-site error sweep over three seeds (rank 3): the log shows whether an outlier (the 1.7e-5 gate_proj of the first run) follows the site or moves with the seed.
    /// </summary>
    [SkippableFact]
    public void ErrorSweep_PerSiteAndSeed_StaysUnderTheTolerance()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        var worst = new Dictionary<string, float>();
        foreach (var site in SiteTable)
            foreach (int seed in new[] { 11, 23, 37 })
            {
                var ad = MakeAdapter(3, 1.5f, OnlySite(site.Proj), seed);
                var merged = Load($"merged-{site.Proj}-{seed}.gguf", MergeEdit(ad));
                float[] expected = Run(merged, null), runtime = Run(model, ad);
                float err = MaxDiff(expected, runtime);
                output.WriteLine($"sweep {site.Proj} seed {seed}: error {err:E3}, effect {MaxDiff(expected, baseline):E3}, tol {Tol(expected):E3}");
                worst[site.Proj] = Math.Max(worst.GetValueOrDefault(site.Proj), err);
                Assert.True(err < Tol(expected), $"{site.Proj} seed {seed}: {err:E3}");
                merged.Dispose(); _owned.Remove(merged);
            }
        output.WriteLine("worst per site: " + string.Join(", ", worst.Select(kv => $"{kv.Key}={kv.Value:E2}")));
    }

    /// <summary>Real LFM2.5 checkpoints are quantized: Q4_0 / Q8_0 base projections plus a delta. No merged oracle exists for packed weights, so the adapter EFFECT is compared with the CPU model on the same GGUF.</summary>
    [SkippableTheory]
    [InlineData("Q4_0")]
    [InlineData("Q8_0")]
    public void PackedBaseProjections_AdapterEffectMatchesTheCpuModel(string quant)
    {
        var pq = Enum.Parse<QuantizationType>(quant);
        var vk = Load($"{quant}.gguf", projQuant: pq);
        var cpu = LoadCpu($"cpu-{quant}.gguf", pq);
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        long before = vk.ComputeMemoryBytes;
        vk.ResetSequenceState();
        float[] vkBase = Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, null));
        vk.ResetSequenceState();
        float[] vkAd = Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        float[] cpuBase = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, null)); cpu.ResetSequenceState();
        float[] cpuAd = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        float[] vkEffect = vkAd.Zip(vkBase, (a, b) => a - b).ToArray(), cpuEffect = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray();
        float err = MaxDiff(vkEffect, cpuEffect);
        output.WriteLine($"{quant} base: effect scale {MaxAbs(cpuEffect):E3}, vulkan-vs-cpu effect error {err:E3}, base vulkan-vs-cpu {MaxDiff(vkBase, cpuBase):E3}; model bytes {before} -> {vk.ComputeMemoryBytes}");
        Assert.True(MaxAbs(cpuEffect) > 1e-2f);
        Assert.True(err < 0.03f * MaxAbs(cpuEffect) + 1e-3f, $"effect error {err:E3} vs scale {MaxAbs(cpuEffect):E3}");
        Assert.Equal(before, vk.ComputeMemoryBytes);   // the adapter path never widens the packed weights
    }

    [SkippableFact]
    public void Admission_RefusesRoutedExpertsRouterRankAndWrongShapeBeforeAnyStateChange()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);

        // Router and routed experts apply now (#2210); what stays refused is a site that does not exist: a router or an expert on a DENSE layer, an expert outside the model, a wrong shape.
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(0, "mlp.gate", 32, 4)));
        Assert.Contains("layer 0 projection 'mlp.gate'", ex.Message);
        ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(2, "mlp.experts.9.gate_proj", 32, 64)));
        Assert.Contains("mlp.experts.9.gate_proj", ex.Message);
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(0, "mlp.experts.1.gate_proj", 32, 64)));   // layer 0 is dense
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(2, "mlp.gate", 32, 3)));                       // 4 experts, not 3
        Assert.Throws<LoraNotSupportedException>(() => ((IModel)model).Forward([1], [0], -1, null, MakeAdapterAt(2, "mlp.experts.1.down_proj", 64, 31)));

        // Wrong layer kind / wrong shape: ArgumentException from the shared validator.
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(0, "q_proj", 32, 32)));
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(0, "in_proj", 31, 96)));

        // Rank above the Vulkan delta kernel limit: refused at admission, naming the limit (not mid-forward).
        var big = MakeAdapter(Math.Max(33, DotLLM.Vulkan.Kernels.LoraDeltaGemvFusedF32Kernel.MaxRank + 1), 1f, OnlySite("q_proj"));
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(big));

        // Nothing above touched the state: the base run is bit-identical, and the model-owned state was never bound to an adapter.
        Assert.Equal(baseline, Run(model, null));
        Assert.Null(model.DefaultStateOwnerForTest.Owner);
    }

    // ── router and routed experts (#2210) ────────────────────────────────────────────────────────────

    private static readonly int[] MoeLayers = [2, 3, 4];

    /// <summary>An adapter on the MoE layers: the router (32 -> 4) and/or routed experts <paramref name="experts"/> (gate / up 32 -> 64, down 64 -> 32), seeded factors.</summary>
    private LoraAdapter MakeMoeAdapter(int rank, float alpha, bool router, string[] expertKinds, int[] experts, int seed = 2210)
    {
        var ad = new LoraAdapter("vk-lfm2-moe", rank, alpha, ["mlp.gate", "mlp.experts"]);
        foreach (int layer in MoeLayers)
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

    private sealed class RoutingTap : DotLLM.Cpu.MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    /// <summary>CPU model effect (adapter minus base) and Vulkan model effect on the same GGUF and the same uncached prompt; Vulkan routes through the adapter-aware MoE path.</summary>
    private (float[] Vk, float[] Cpu, float Base) Effects(VulkanLfm2MoeTransformerModel vk, Lfm2MoeTransformerModel cpu, ILoraAdapter ad)
    {
        vk.ResetSequenceState();
        float[] vkBase = Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, null));
        vk.ResetSequenceState();
        float[] vkAd = Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        cpu.ResetSequenceState();
        float[] cpuBase = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, null));
        cpu.ResetSequenceState();
        float[] cpuAd = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        return (vkAd.Zip(vkBase, (a, b) => a - b).ToArray(), cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray(), MaxDiff(vkBase, cpuBase));
    }

    public static IEnumerable<object[]> MoeSiteClasses() =>
    [
        ["router", true, new[] { "gate_proj" }, Array.Empty<int>()],       // router only (expert list empty: no expert sites)
        ["gate", false, new[] { "gate_proj" }, new[] { 1, 3 }],
        ["up", false, new[] { "up_proj" }, new[] { 1, 3 }],
        ["down", false, new[] { "down_proj" }, new[] { 1, 3 }],
        ["all", true, new[] { "gate_proj", "up_proj", "down_proj" }, new[] { 0, 1, 2, 3 }],
    ];

    [SkippableTheory]
    [MemberData(nameof(MoeSiteClasses))]
    public void RouterAndRoutedExperts_EffectMatchesTheCpuModel(string label, bool router, string[] kinds, int[] experts)
    {
        var vk = Load("base.gguf");
        var cpu = LoadCpu("cpu.gguf");
        var ad = MakeMoeAdapter(4, 6f, router, kinds, experts);
        var (vkEffect, cpuEffect, baseDiff) = Effects(vk, cpu, ad);
        float err = MaxDiff(vkEffect, cpuEffect), scale = MaxAbs(cpuEffect);
        output.WriteLine($"{label}: effect scale {scale:E3}, vulkan-vs-cpu effect error {err:E3} ({err / scale:P2}), base vulkan-vs-cpu {baseDiff:E3}, expert dispatches so far {vk.LoraExpertDispatches}");
        Assert.True(scale > 1e-2f, $"{label}: the adapter has no measurable effect on the CPU reference");
        Assert.True(err < 0.03f * scale + 1e-3f, $"{label}: effect error {err:E3} vs scale {scale:E3}");
        if (experts.Length > 0) Assert.True(vk.LoraExpertDispatches > 0, "the expert hooks never ran");
    }

    [SkippableFact]
    public void Router_ChangesTheSelectedExperts_AsOnTheCpuModel()
    {
        // The router delta joins the logits BEFORE the top-k: with 4 experts / top-2 it must be able to change the SELECTION, not only the weights.
        var cpu = LoadCpu("cpu.gguf");
        var ad = MakeMoeAdapter(4, 12f, router: true, [], []);
        var baseTap = new RoutingTap(); var adTap = new RoutingTap();
        try
        {
            DotLLM.Cpu.MoeRoutingProbe.Sink = baseTap; cpu.ResetSequenceState();
            Rows(((IModel)cpu).Forward([1, 4, 7, 2, 9], [0, 1, 2, 3, 4], -1, null, null));
            DotLLM.Cpu.MoeRoutingProbe.Sink = adTap; cpu.ResetSequenceState();
            Rows(((IModel)cpu).Forward([1, 4, 7, 2, 9], [0, 1, 2, 3, 4], -1, null, ad));
        }
        finally { DotLLM.Cpu.MoeRoutingProbe.Sink = null; }
        static HashSet<(int, int, int)> Sel(RoutingTap t) => t.Calls.SelectMany((c, call) => Enumerable.Range(0, c.Length / 2).SelectMany(tok => new[] { (call, tok, c[tok * 2]), (call, tok, c[tok * 2 + 1]) })).ToHashSet();
        var changed = Sel(baseTap).Except(Sel(adTap)).Count();
        output.WriteLine($"router adapter changed {changed} (layer, token, expert) selections of {Sel(baseTap).Count}");
        Assert.True(changed > 0, "the router adapter did not move any selection: the test could not distinguish before-top-k from after-top-k");
        // ... and the Vulkan model follows the CPU model's effect on exactly this adapter (the Vulkan top-k saw the delta too).
        var vk = Load("base.gguf");
        var (vkEffect, cpuEffect, _) = Effects(vk, cpu, ad);
        float err = MaxDiff(vkEffect, cpuEffect), scale = MaxAbs(cpuEffect);
        output.WriteLine($"selection-moving router: effect scale {scale:E3}, error {err:E3} ({err / scale:P2})");
        Assert.True(err < 0.03f * scale + 1e-3f);
    }

    [SkippableTheory]
    [InlineData("SkipRouter", true, "gate_proj,up_proj,down_proj")]
    [InlineData("SkipExperts", false, "gate_proj,up_proj,down_proj")]
    [InlineData("SkipExpertDown", false, "down_proj")]
    public void MoeMutants_MustFailTheCpuEffectParity(string mutantName, bool router, string kindList)
    {
        var vk = Load("base.gguf");
        var cpu = LoadCpu("cpu.gguf");
        var ad = MakeMoeAdapter(4, 6f, router, kindList.Split(','), router ? [] : [1, 3]);
        var (vkOk, cpuEffect, _) = Effects(vk, cpu, ad);
        float tol = 0.03f * MaxAbs(cpuEffect) + 1e-3f;
        Assert.True(MaxDiff(vkOk, cpuEffect) < tol);   // control
        vk.LoraMut = Enum.Parse<VulkanLfm2MoeTransformerModel.LoraMutantVk>(mutantName);
        var (vkMut, _, _) = Effects(vk, cpu, ad);
        float err = MaxDiff(vkMut, cpuEffect);
        output.WriteLine($"{mutantName}: error {err:E3} vs tolerance {tol:E3}");
        Assert.True(err > 3 * tol, $"mutant {mutantName} survived: error {err:E3}");
    }

    [SkippableFact]
    public void MoeAdapter_ZeroScale_StaysWithinNoiseOfBase_AndSwitchingBackIsExact()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        var zero = MakeMoeAdapter(4, 0f, router: true, ["gate_proj", "up_proj", "down_proj"], [0, 1, 2, 3]);
        float[] withZero = Run(model, zero);
        // alpha 0 folds into B, so every delta is exactly +0; the adapter-aware MoE routes (indexed kernels instead of the grouped coopmat ones) may differ from the base routes by kernel noise only.
        float d = MaxDiff(baseline, withZero);
        output.WriteLine($"zero-scale MoE adapter vs base: max difference {d:E3} (scale {MaxAbs(baseline):E3})");
        Assert.True(d < Tol(baseline));
        var live = MakeMoeAdapter(4, 6f, router: true, ["gate_proj", "up_proj", "down_proj"], [1, 3]);
        Assert.NotEqual(baseline, Run(model, live));
        Assert.Equal(baseline, Run(model, null));   // nothing left behind: the base routes are bit-identical again
    }

    private LoraAdapter MakeAdapterAt(int layer, string proj, int inDim, int outDim)
    {
        var ad = new LoraAdapter("bad", 2, 2f, [proj]);
        ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * 2), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        _owned.Add(ad);
        return ad;
    }

    [SkippableFact]
    public void SupportsRuntimeLora_IsTrue() => Assert.True(Load("base.gguf").SupportsRuntimeLora);
}
