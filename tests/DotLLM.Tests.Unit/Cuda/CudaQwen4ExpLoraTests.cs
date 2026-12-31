using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA Qwen4-Exp host (#2168, #2143): the CUDA mirror of <c>Qwen4ExpLoraTests</c> (CPU, merged-weights reference) on the same tiny checkpoint. Site contract =
/// <c>Qwen4ExpLoraContext.Validate</c> (QSA q/k/v/o, Gated-DeltaNet in_proj_qkv/z/a/b/out_proj, routed experts; nothing else), applied through the fused F16 delta kernel
/// (<c>lora_delta_f16.cu</c>) with the BF16 stage-1 tmp default of this host. The CPU model with the same adapter is the oracle, and a CUDA model loaded from the adapter MERGED into the
/// weights is the second reference. Every adapter's factors are pre-rounded to F16 (what the device holds), so the comparison measures the wiring, not the factor storage format.
/// Run on the RTX 3060 box (framework); each bound's comment records the measurement it was set from.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4ExpLoraTests : IDisposable
{
    private const int Rank = 6;
    private const float Alpha = 9f;                       // scale 1.5
    // CUDA vs CPU runtime LoRA: the base paths already differ by F16 K/V + staging noise, so the bound is a floor plus a small fraction of the adapter's effect; BF16 tmp rounds the stage-1 sum to 2^-9.
    private const float AbsTol = 2e-3f, RelTol = 5e-3f, EffectFrac = 0.01f, BfEffectFrac = 0.03f, MutantFrac = 0.10f, EffectMin = 2e-3f;
    // The compact arm (BF16 residual, F16 mixer scratch, F16-activation delta, BF16 stage-1 tmp: the production default) compared on the adapter EFFECT. #2252 review: the old 25% let
    // DropScale (0.087 of 0.351 = 25%) survive; the bound now sits between the healthy compact maximum and the mutants, which must clear CompactMutantFrac.
    // RTX 3060 (framework, 2026-12-05, 17cfd1854): healthy compact max |effect diff| / effect 0.0071..0.171 over the 13 kinds (worst: mlp_hyper_connection block_inject 0.171 and
    // input_mix_weight_up 0.170, small effects near the ~1.5e-2 absolute compact floor), 0.008..0.129 in the mutant runs; the compact mutants: DropScale 0.59, every other 1.0..1.17.
    // #2308: the device n-gram (PLE) branch (#2289, default-on on CUDA; F16 gathered rows and F16 key / value projections) moved the compact arm's absolute error: the healthy
    // shared_expert_gate row (effect 1.585e-1) went 1.690e-2 -> 3.537e-2 (|effect diff| / effect 0.107 -> 0.223, over the 20% fraction) with DOTLLM_CUDA_Q4E_PLE_DEVICE=0 restoring 1.690e-2 exactly, while the
    // compact KL against the CPU oracle is unchanged within noise over nine fixtures (CudaQwen4ExpParityTests, PLE device on vs off). The error is an ABSOLUTE floor (the effect-sized rows are
    // unaffected: 0.0083..0.161 of the effect everywhere else), so the healthy gate gets a floor term, CompactAbsFloor, instead of a larger fraction: bound = 20% of the effect + 2.5e-2 + AbsTol.
    // Measured healthy 3.537e-2 against a bound of 5.87e-2 on that row (1.7x); the mutant bar (40% of the effect, 6.3e-2 there) is untouched and the mutant moves that row by 1.0x the effect (1.585e-1).
    private const float CompactEffectFrac = 0.20f, CompactMutantFrac = 0.40f, CompactAbsFloor = 2.5e-2f;
    private static readonly Qwen4ExpReferenceFixture Fx = Qwen4ExpReferenceFixture.Load("tiny_model.json");

    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-cuda-lora-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _d = [];

    public CudaQwen4ExpLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        for (int i = _d.Count - 1; i >= 0; i--) _d[i].Dispose();   // reverse of registration: each model before the GgufFile it reads
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    // ── fixtures ──

    private string Gguf(string file, Func<string, float[], float[]>? edit = null)
    {
        string path = Path.Combine(_dir, file);
        if (!File.Exists(path)) File.WriteAllBytes(path, Qwen4ExpTinyGguf.Build(Fx, editTensor: edit));
        return path;
    }

    private Qwen4ExpTransformerModel Cpu(string file, Func<string, float[], float[]>? edit = null)
    {
        var (m, g, _) = DotLLM.Models.ModelLoader.LoadFromGguf(Gguf(file, edit));
        _d.Add(g); _d.Add(m);
        return (Qwen4ExpTransformerModel)m;
    }

    private CudaQwen3MoeHybridTransformerModel Gpu(string ptx, string file, Func<string, float[], float[]>? edit = null,
        CudaQwen4ExpPrecision precision = CudaQwen4ExpPrecision.Reference, DotLLM.Core.Moe.MoeOffloadOptions? moeOffload = null)
    {
        var m = Q4eCudaRig.LoadCuda(Gguf(file, edit), ptx, precision, out var g, moeOffload);
        _d.Add(g); _d.Add(m);
        return m;
    }

    private static readonly Dictionary<string, string> TensorOf = new()
    {
        ["q_proj"] = "attn_q.weight", ["k_proj"] = "attn_k.weight", ["v_proj"] = "attn_v.weight", ["o_proj"] = "attn_output.weight",
        ["in_proj_qkv"] = "attn_qkv.weight", ["in_proj_z"] = "attn_gate.weight", ["in_proj_a"] = "ssm_alpha.weight",
        ["in_proj_b"] = "ssm_beta.weight", ["out_proj"] = "ssm_out.weight",
    };

    private sealed record Site(int Layer, string Proj, int In, int Out, float[] A, float[] B);   // A [out, rank], B [rank, in]

    private static float F16(float v) => (float)(Half)v;

    private static List<Site> Sites(ModelConfig cfg, int seed, bool experts = true, Func<int, string, bool>? keep = null)
    {
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, nH = cfg.NumAttentionHeads, d = cfg.HeadDim;
        var gdn = cfg.GdnConfig!.Value;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState, vDim = gdn.NVHead * gdn.DState;
        var sites = new List<Site>();
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = F16((float)(rng.NextDouble() * 2 - 1) * s); return a; }
        void Add(int layer, string proj, int inDim, int outDim)
        {
            if (keep is not null && !keep(layer, proj)) return;
            sites.Add(new Site(layer, proj, inDim, outDim, R(outDim * Rank, 0.5f), R(Rank * inDim, 0.5f / MathF.Sqrt(inDim))));
        }
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (cfg.HybridLayout!.LayerKind[l] == HybridLayerKind.GatedDeltaNet)
            {
                Add(l, "in_proj_qkv", hidden, convDim); Add(l, "in_proj_z", hidden, vDim);
                Add(l, "in_proj_a", hidden, gdn.NVHead); Add(l, "in_proj_b", hidden, gdn.NVHead); Add(l, "out_proj", vDim, hidden);
            }
            else
            {
                int kv = cfg.HybridLayout.HeadCountKv[l] * d;
                Add(l, "q_proj", hidden, 2 * nH * d); Add(l, "k_proj", hidden, kv); Add(l, "v_proj", hidden, kv); Add(l, "o_proj", nH * d, hidden);
            }
        }
        if (experts)
        {
            int inter = cfg.Moe!.MoeIntermediateSize;
            Add(1, "mlp.experts.3.gate_proj", hidden, inter); Add(1, "mlp.experts.3.up_proj", hidden, inter); Add(2, "mlp.experts.5.down_proj", inter, hidden);
        }
        return sites;
    }

    private LoraAdapter Adapter(string name, IEnumerable<Site> sites, float alpha = Alpha)
    {
        var list = sites.ToList();
        var ad = new LoraAdapter(name, Rank, alpha, list.Select(s => s.Proj).Distinct().ToList());
        foreach (var s in list)
        {
            nint a = LoraAdapter.AllocAligned(s.A.Length), b = LoraAdapter.AllocAligned(s.B.Length);
            s.A.AsSpan().CopyTo(new Span<float>((void*)a, s.A.Length));
            s.B.AsSpan().CopyTo(new Span<float>((void*)b, s.B.Length));
            ad.AddLayerWeights(s.Layer, s.Proj, new LoraLayerWeights(a, b, s.In, s.Out));
        }
        _d.Add(ad);
        return ad;
    }

    /// <summary>The fixture tensor edit that merges <paramref name="sites"/> into the weights: W[out, in] += scale * A[out, r] B[r, in].</summary>
    private static Func<string, float[], float[]> Merge(IEnumerable<Site> sites)
    {
        var byTensor = new Dictionary<string, List<(Site S, int Expert)>>();
        foreach (var s in sites)
        {
            string tensor; int expert = -1;
            if (s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal))
            {
                var parts = s.Proj.Split('.');
                expert = int.Parse(parts[2]);
                tensor = parts[3] switch { "gate_proj" => "ffn_gate_exps.weight", "up_proj" => "ffn_up_exps.weight", _ => "ffn_down_exps.weight" };
            }
            else tensor = TensorOf.TryGetValue(s.Proj, out var known) ? known : Qwen4ExpLoraTests.ExtraTensorOf(s.Proj);
            string key = s.Layer == Qwen4ExpLoraSites.HeadLayer ? tensor : $"blk.{s.Layer}.{tensor}";
            if (!byTensor.TryGetValue(key, out var list)) byTensor[key] = list = [];
            list.Add((s, expert));
        }
        return (name, data) =>
        {
            if (!byTensor.TryGetValue(name, out var list)) return data;
            var w = (float[])data.Clone();
            float scale = Alpha / Rank;
            foreach (var (s, expert) in list)
            {
                long baseOff = expert < 0 ? 0 : (long)expert * s.Out * s.In;
                for (int o = 0; o < s.Out; o++)
                    for (int i = 0; i < s.In; i++)
                    {
                        float acc = 0;
                        for (int r = 0; r < Rank; r++) acc += s.A[o * Rank + r] * s.B[r * s.In + i];
                        w[baseOff + (long)o * s.In + i] += scale * acc;
                    }
            }
            return w;
        };
    }

    private static int[] Ids => Fx.I64("ids").Select(v => (int)v).ToArray();
    private static int[] Pos(int n, int start = 0) => Enumerable.Range(start, n).ToArray();
    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }
    private static float MaxDiff(float[] a, float[] b) { Assert.Equal(a.Length, b.Length); float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private float[] CpuRun(Qwen4ExpTransformerModel m, int[] ids, ILoraAdapter? ad) { m.ResetSequenceState(); return Rows(m.Forward(ids, Pos(ids.Length), -1, kvCache: null, ad)); }

    private static float[] GpuRun(CudaQwen3MoeHybridTransformerModel m, int[] ids, ILoraAdapter? ad, bool decode = false)
    {
        var kv = m.CreateKvCache(Fx.Int("seq_len") + 8);
        float[] r = Rows(m.Forward(ids, Pos(ids.Length), -1, kv, ad));
        if (decode) r = r.Concat(Rows(m.Forward([3], [ids.Length], -1, kv, ad))).ToArray();
        return r;
    }

    private void AssertClose(float[] cpu, float[] gpu, string what, float effect, float effectFrac = EffectFrac)
    {
        Assert.Equal(cpu.Length, gpu.Length);
        for (int i = 0; i < cpu.Length; i++)
        {
            Assert.True(float.IsFinite(gpu[i]), $"{what}: non-finite CUDA logit at {i}");
            float bar = AbsTol + RelTol * MathF.Abs(cpu[i]) + effectFrac * effect;
            Assert.True(MathF.Abs(cpu[i] - gpu[i]) <= bar, $"{what}: col {i} cpu={cpu[i]:F6} cuda={gpu[i]:F6} |diff|={MathF.Abs(cpu[i] - gpu[i]):E3} > {bar:E3}");
        }
    }

    // ── tests ──

    public static IEnumerable<object[]> SiteCases()
    {
        // Layers of the tiny fixture: kinds come from the checkpoint, so the cases are (layer, site) pairs resolved at run time.
        foreach (string s in new[] { "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj" }) yield return [s, true];
        foreach (string s in new[] { "q_proj", "k_proj", "v_proj", "o_proj" }) yield return [s, false];
        foreach (string s in new[] { "mlp.experts.3.gate_proj", "mlp.experts.3.up_proj", "mlp.experts.5.down_proj" }) yield return [s, false];
    }

    /// <summary>Each site kind alone on every layer that has it: CUDA matches the CPU oracle, the adapter has a real effect, and the CUDA hook reached the site.</summary>
    [SkippableTheory]
    [MemberData(nameof(SiteCases))]
    public void SingleSite_MatchesCpu_AndHasARealEffect(string site, bool gdn)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var cpu = Cpu("base.gguf"); var gpu = Gpu(ptx, "base.gguf");
        var cfg = cpu.Config;
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] cpuBase = CpuRun(cpu, ids, null);
        bool expert = site.StartsWith("mlp.experts.", StringComparison.Ordinal);
        for (int layer = 0; layer < cfg.NumLayers; layer++)
        {
            bool layerIsGdn = cfg.HybridLayout!.LayerKind[layer] == HybridLayerKind.GatedDeltaNet;
            if (!expert && layerIsGdn != gdn) continue;
            if (expert && !(site.Contains(".3.") ? layer == 1 : layer == 2)) continue;
            var sites = Sites(cfg, seed: 40 + layer, experts: expert, keep: (l, p) => l == layer && p == site);
            Assert.Single(sites);
            var adapter = Adapter($"one-{layer}-{site}", sites);
            float[] cpuAd = CpuRun(cpu, ids, adapter);
            float effect = MaxDiff(cpuBase, cpuAd);
            float[] gpuAd = GpuRun(gpu, ids, adapter);
            long applied = gpu.StagedLoraHook!.AppliedSites;
            _out.WriteLine($"layer {layer} '{site}': CPU effect {effect:E3}, CUDA hook applications {applied}");
            Assert.True(effect > EffectMin, $"layer {layer} '{site}': the adapter barely moves the CPU logits ({effect:E3}); parity would be vacuous");
            Assert.True(applied >= 1, $"layer {layer} '{site}': the CUDA hook never reached the site");
            AssertClose(cpuAd, gpuAd, $"layer {layer} '{site}'", effect, EffectFrac);
        }
    }

    /// <summary>Every site in one adapter, prefill (and prefill + decode through the KV handle), both stage-1 tmp modes: BF16 (the default of this host) against its looser bound.</summary>
    [SkippableTheory]
    [InlineData(false, null)]
    [InlineData(true, null)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void AllSites_MatchCpu(bool decode, bool? tmpBf16)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var cpu = Cpu("base.gguf"); var gpu = Gpu(ptx, "base.gguf");
        gpu.LoraTmpBf16Override = tmpBf16;
        var adapter = Adapter("all", Sites(cpu.Config, seed: 3));
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] CpuSeq(ILoraAdapter? ad)
        {
            cpu.ResetSequenceState();
            float[] r = Rows(cpu.Forward(ids, Pos(T), -1, kvCache: null, ad));
            return decode ? r.Concat(Rows(cpu.Forward([3], [T], -1, kvCache: null, ad))).ToArray() : r;   // the CPU model continues its own state at position > 0
        }
        float[] cpuBase = CpuSeq(null), cpuAd = CpuSeq(adapter);
        float[] gpuAd = GpuRun(gpu, ids, adapter, decode);
        float effect = MaxDiff(cpuBase, cpuAd);
        _out.WriteLine($"all sites, decode={decode}, tmpBf16={tmpBf16?.ToString() ?? "default"}: CPU effect {effect:E3}, hook applications {gpu.StagedLoraHook!.AppliedSites}");
        Assert.True(effect > EffectMin);
        AssertClose(cpuAd, gpuAd, "all sites", effect, tmpBf16 != false ? BfEffectFrac : EffectFrac);
    }

    /// <summary>Routed-expert sites only, every projection of experts 3 and 4 on layers 1 and 2: the part the CPU leg applies (the device applies the rest).</summary>
    private static List<Site> ExpertOnlySites(ModelConfig cfg, int seed)
    {
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, inter = cfg.Moe!.MoeIntermediateSize;
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = F16((float)(rng.NextDouble() * 2 - 1) * s); return a; }
        var sites = new List<Site>();
        foreach (int layer in new[] { 1, 2 })
            foreach (int e in new[] { 3, 4 })
                foreach (var (proj, inDim, outDim) in new[] { ("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden) })
                    sites.Add(new Site(layer, $"mlp.experts.{e}.{proj}", inDim, outDim, R(outDim * Rank, 0.5f), R(Rank * inDim, 0.5f / MathF.Sqrt(inDim))));
        return sites;
    }

    /// <summary>One run of the CPU-leg LoRA comparison on the K-quant fixture (Q4_K banks; the CPU leg needs quantized banks).</summary>
    private sealed record CpuLegResult(float EffectResident, float ErrVsResident, float EffectCpu, float ErrVsCpu, long Computed, float BaseDiff, double RelL2VsResident,
        long Streamed, double BaseFloorL2);

    // The CPU-leg comparison's adapter scale: 3x the class default. The CPU leg's Q4_K expert kernels quantize their activations to Q8_K and the device's expert
    // GEMMs round differently, so the CPU-leg model and the resident model differ by an ADDITIVE floor that does not shrink with the adapter (RTX 3060, 2026-12-05: |base_leg - base_resident|_2 =
    // 0.18 with every expert on the CPU leg, and |effect_leg - effect_resident|_2 = 0.11-0.28 for every alpha from x0.1 to x3, i.e. effect relL2 1.23 / 0.42 / 0.195 /
    // 0.031). It is not routing: the top-k ids of the two CUDA models agree in 95 of 96 (row, layer) pairs at x1 and in all of them at x3. It is not the LoRA math: the
    // CPU leg's kernel matches a double-precision merged reference with fixed routing (MoeRoutedLoraDoubleReferenceTests, effect relL2 1.5e-2). At x3 the adapter's
    // effect (L2 ~6) dominates the floor, so the bound can be tight while a scale-proportional defect still moves the effect by ~70%.
    private const float CpuLegAlpha = 3 * Alpha;

    /// <summary>
    /// Adapter's EFFECT (adapted minus base logits) on the CPU-leg model against the effect on the same checkpoint with every expert resident on the device:
    /// both sides share every device path except the expert arithmetic, so the base quantization noise between the CPU kernels and the device kernels
    /// (the 5.5e-2 that made the old CPU-oracle comparison blind) mostly cancels. Both CPU-leg runs keep every routed expert on the CPU (the expert stream's
    /// split forced to 0): without that, the no-adapter run streamed part of the experts to the device (an adapted run never does), so its base logits looked
    /// closer to the resident model's than the CPU leg really is.
    /// </summary>
    private CpuLegResult CpuLegEffect(string ptx, bool decode, CudaMoeHostExperts.LoraMutant mutant)
    {
        string path = Path.Combine(_dir, "kq256.gguf");
        if (!File.Exists(path)) File.WriteAllBytes(path, CudaQwen4ExpParityTests.Build(4));
        var (cm, cg, _) = DotLLM.Models.ModelLoader.LoadFromGguf(path);
        _d.Add(cg); _d.Add(cm);
        var cpu = (Qwen4ExpTransformerModel)cm;
        var resident = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var rg);
        _d.Add(rg); _d.Add(resident);
        var leg = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var gg,
            new DotLLM.Core.Moe.MoeOffloadOptions { CpuMoeLayers = DotLLM.Core.Moe.MoeOffloadOptions.AllLayers, CpuThreads = 2 });
        _d.Add(gg); _d.Add(leg);
        resident.LoraTmpBf16Override = false; leg.LoraTmpBf16Override = false;
        Assert.Equal(0, resident.CpuMoeLayers);
        Assert.True(leg.CpuMoeLayers > 0);
        var adapter = Adapter("experts-cpu-moe", ExpertOnlySites(cpu.Config, seed: 3), CpuLegAlpha);
        int T = 24; int[] ids = DotLLM.Tests.Unit.Vulkan.VulkanQwen4ExpParityTests.Ids(T, cpu.Config.VocabSize, seed: 9);
        float[] CpuSeq(ILoraAdapter? ad)
        {
            cpu.ResetSequenceState();
            float[] r = Rows(cpu.Forward(ids, Pos(T), -1, kvCache: null, ad));
            return decode ? r.Concat(Rows(cpu.Forward([3], [T], -1, kvCache: null, ad))).ToArray() : r;
        }
        float[] cpuBase = CpuSeq(null), cpuAd = CpuSeq(adapter);
        float[] resBase = GpuRun(resident, ids, null, decode), resAd = GpuRun(resident, ids, adapter, decode);
        long before = leg.CpuMoeExpertsComputed, streamedBefore = leg.CpuMoeExpertsStreamed;
        float[] legBase, legAd;
        CudaMoeExpertStream.TestSplit = _ => 0;   // every expert on the CPU leg, with and without the adapter
        try
        {
            legBase = GpuRun(leg, ids, null, decode);
            CudaMoeHostExperts.TestLoraMutant = mutant;
            legAd = GpuRun(leg, ids, adapter, decode);
        }
        finally { CudaMoeHostExperts.TestLoraMutant = CudaMoeHostExperts.LoraMutant.None; CudaMoeExpertStream.TestSplit = null; }
        float[] D(float[] x, float[] y) => x.Zip(y, (p, q) => p - q).ToArray();
        float effectRes = MaxDiff(resBase, resAd), effectCpu = MaxDiff(cpuBase, cpuAd);
        var r2 = new CpuLegResult(effectRes, MaxDiff(D(resAd, resBase), D(legAd, legBase)), effectCpu, MaxDiff(D(cpuAd, cpuBase), D(legAd, legBase)),
            leg.CpuMoeExpertsComputed - before, MaxDiff(resBase, legBase), RelL2(D(resAd, resBase), D(legAd, legBase)),
            leg.CpuMoeExpertsStreamed - streamedBefore, L2(D(resBase, legBase)) / L2(D(resAd, resBase)));
        _out.WriteLine($"[{mutant}] decode={decode}: effect resident {r2.EffectResident:E3}, CPU {r2.EffectCpu:E3}; |effect_leg - effect_resident| {r2.ErrVsResident:E3} "
            + $"({r2.ErrVsResident / r2.EffectResident:P1}); |effect_leg - effect_cpu| {r2.ErrVsCpu:E3} ({r2.ErrVsCpu / r2.EffectCpu:P1}); base |leg - resident| {r2.BaseDiff:E3}; effect relL2 vs resident {r2.RelL2VsResident:E3}; base |leg - resident|_2 / |effect|_2 {r2.BaseFloorL2:E3}; CPU-leg experts {r2.Computed}, streamed {r2.Streamed}");
        return r2;
    }

    /// <summary>
    /// #2292: with an adapter on routed experts the MoE body takes the per-expert loop, whose multi-row Q4_K projections used to widen the expert to F32
    /// (rule 2). They now read the blocks in place. Resident kq256 (Q4_K experts), 24-row prefill: MMQ arm vs widen arm (<see cref="CudaKernels.DisableMoeMmq"/>),
    /// both against the CPU oracle with the same adapter; the path counters prove each arm; a decode mutant must move the logits far more.
    /// </summary>
    [SkippableFact]
    public void ExpertLora_PerExpertLoop_ReadsTheBlocksInPlace()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(_dir, "kq256.gguf");
        if (!File.Exists(path)) File.WriteAllBytes(path, CudaQwen4ExpParityTests.Build(4));
        var (cm, cg, _) = DotLLM.Models.ModelLoader.LoadFromGguf(path);
        _d.Add(cg); _d.Add(cm);
        var cpu = (Qwen4ExpTransformerModel)cm;
        var gpu = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Reference, out var rg);
        _d.Add(rg); _d.Add(gpu);
        gpu.LoraTmpBf16Override = false;
        var adapter = Adapter("experts-mmq", ExpertOnlySites(cpu.Config, seed: 5), CpuLegAlpha);
        int T = 24; int[] ids = DotLLM.Tests.Unit.Vulkan.VulkanQwen4ExpParityTests.Ids(T, cpu.Config.VocabSize, seed: 13);
        float[] cpuAd = CpuRun(cpu, ids, adapter);
        bool prior = CudaKernels.DisableMoeMmq;
        try
        {
            var s0 = CudaMoeFfn.ProjectionSnapshot();
            CudaKernels.DisableMoeMmq = false;
            float[] on = GpuRun(gpu, ids, adapter);
            var s1 = CudaMoeFfn.ProjectionSnapshot();
            CudaKernels.DisableMoeMmq = true;
            float[] off = GpuRun(gpu, ids, adapter);
            var s2 = CudaMoeFfn.ProjectionSnapshot();
            CudaKernels.DisableMoeMmq = false;
            CudaKernels.TestMoeMmqMutant = 1;
            float[] bad;
            try { bad = GpuRun(gpu, ids, adapter); }
            finally { CudaKernels.TestMoeMmqMutant = 0; }

            long onIn = CudaMoeFfn.ProjectionCount(QuantizationType.Q4_K, CudaMoeFfn.ProjectionPath.InPlace, s0) - CudaMoeFfn.ProjectionCount(QuantizationType.Q4_K, CudaMoeFfn.ProjectionPath.InPlace, s1);
            long onW = CudaMoeFfn.ProjectionCount(QuantizationType.Q4_K, CudaMoeFfn.ProjectionPath.Widen, s0) - CudaMoeFfn.ProjectionCount(QuantizationType.Q4_K, CudaMoeFfn.ProjectionPath.Widen, s1);
            long offIn = CudaMoeFfn.ProjectionCount(QuantizationType.Q4_K, CudaMoeFfn.ProjectionPath.InPlace, s1) - CudaMoeFfn.ProjectionCount(QuantizationType.Q4_K, CudaMoeFfn.ProjectionPath.InPlace, s2);
            long offW = CudaMoeFfn.ProjectionCount(QuantizationType.Q4_K, CudaMoeFfn.ProjectionPath.Widen, s1) - CudaMoeFfn.ProjectionCount(QuantizationType.Q4_K, CudaMoeFfn.ProjectionPath.Widen, s2);
            double onCpu = RelL2(cpuAd, on), offCpu = RelL2(cpuAd, off), onOff = RelL2(off, on), mut = RelL2(off, bad);
            _out.WriteLine($"EXPERT-PATHS LoRA on arm Q4_K in-place {onIn} widen {onW}; off arm in-place {offIn} widen {offW}");
            _out.WriteLine($"LoRA experts: relL2 vs CPU oracle MMQ {onCpu:E3}, widen {offCpu:E3}; MMQ vs widen {onOff:E3}; mutant 1 vs widen {mut:E3}");
            Assert.True(onIn > 0 && onW == 0, $"the adapted MMQ arm ran {onIn} in-place and {onW} widen Q4_K projections");
            Assert.True(offW > 0 && offIn == 0, $"the adapted widen arm ran {offIn} in-place and {offW} widen Q4_K projections");
            Assert.True(onCpu < 1.5 * offCpu + 1e-3, $"MMQ is further from the CPU oracle ({onCpu:E3}) than the widen path ({offCpu:E3})");
            Assert.True(mut > 10 * onOff && mut > 2e-2, $"mutant relL2 {mut:E3} not separated from the on/off difference {onOff:E3}");
        }
        finally { CudaKernels.DisableMoeMmq = prior; }
    }

    private static double L2(float[] a) { double s = 0; foreach (float v in a) s += (double)v * v; return Math.Sqrt(s); }

    // relL2 of the effect difference: max-abs is dominated by single logits, while a partial failure of the adapter moves every row.
    private static double RelL2(float[] want, float[] got)
    {
        double num = 0, den = 0;
        for (int i = 0; i < want.Length; i++) { double d = got[i] - want[i]; num += d * d; den += (double)want[i] * want[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    // Healthy CPU-leg effect error against the all-resident CUDA effect, as a fraction of that effect; the mutants below must exceed it.
    // RTX 3060 (2026-12-05, 0f67917a4 + this change), expert-only adapter at CpuLegAlpha on kq256, every expert on the CPU leg: healthy 0.0284 (prefill) / 0.0281
    // (decode), equal to the CPU leg's own base floor |base_leg - base_resident|_2 / |effect|_2 = 0.029; mutants: scale x0.5 0.683, drop down_proj 0.707, wrong
    // expert id 1.296. The previous 0.35 bound (alpha 9, healthy 0.195) was set over that additive floor (0.18 L2 against an effect of 1.45 L2), hidden because the
    // no-adapter run streamed experts to the device (base floor 0.034 there, 0.179 with the CPU leg doing all of them).
    private const double CpuLegEffectRelL2 = 0.10;

    /// <summary>
    /// #2184: with every layer's routed experts on the CPU leg (<c>--cpu-moe</c>), the adapter's effect equals its effect on the all-resident CUDA model: the expert
    /// deltas run on the CPU leg from the adapter itself, the other sites on the device. Compared against the resident CUDA model rather than the CPU oracle: the
    /// oracle's base quantization noise (5.5e-2) is the size of the expert-only effect (9.6e-2), which hid partial failures behind a 70% bound.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSites_WithCpuExpertLayers_MatchResidentCuda(bool decode)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var r = CpuLegEffect(ptx, decode, CudaMoeHostExperts.LoraMutant.None);
        Assert.True(r.Computed > 0, "the CPU leg computed no experts");
        Assert.Equal(0, r.Streamed);   // the forced split kept every expert on the CPU leg
        Assert.True(r.EffectResident > EffectMin && r.EffectCpu > EffectMin);
        Assert.True(r.RelL2VsResident < CpuLegEffectRelL2,
            $"the adapter's effect on the CPU-expert layers differs from the resident CUDA effect by relL2 {r.RelL2VsResident:E3} (max-abs {r.ErrVsResident:E3} of {r.EffectResident:E3})");
    }

    /// <summary>Partial failures of the CPU leg's adapter (drop down_proj only, halve the scale, look up the wrong expert) must each exceed the healthy bound.</summary>
    [SkippableTheory]
    [InlineData("DropDown")]
    [InlineData("HalfScale")]
    [InlineData("WrongExpert")]
    public void CpuLegMutants_BreakTheResidentComparison(string mutantName)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var mutant = Enum.Parse<CudaMoeHostExperts.LoraMutant>(mutantName);
        var r = CpuLegEffect(ptx, decode: false, mutant);
        Assert.Equal(0, r.Streamed);
        Assert.True(r.RelL2VsResident > CpuLegEffectRelL2,
            $"mutant {mutant} survived: effect relL2 vs resident {r.RelL2VsResident:E3} <= {CpuLegEffectRelL2:E1}");
    }

    /// <summary>CUDA runtime LoRA equals the same CUDA model loaded from the adapter MERGED into the weights (the exact statement about the projection wiring), and differs from the base.</summary>
    [SkippableFact]
    public void Runtime_EqualsMergedWeights_OnCuda()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var gpu = Gpu(ptx, "base.gguf");
        var sites = Sites(gpu.Config, seed: 3);
        var adapter = Adapter("all", sites);
        var merged = Gpu(ptx, "merged.gguf", Merge(sites));
        gpu.LoraTmpBf16Override = false;     // F32 stage-1 tmp isolates the wiring; the BF16 default is bounded by AllSites_MatchCpu
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] baseline = GpuRun(gpu, ids, null), runtime = GpuRun(gpu, ids, adapter), reference = GpuRun(merged, ids, null);
        float effect = MaxDiff(reference, baseline), diff = MaxDiff(reference, runtime);
        _out.WriteLine($"runtime vs merged {diff:E3}, adapter effect {effect:E3}");
        Assert.True(effect > 0.05f, $"the adapter barely changes the logits ({effect:E3})");
        Assert.True(diff < 0.02f * effect + 1e-3f, $"runtime vs merged: {diff:E3} (effect {effect:E3})");
    }

    /// <summary>
    /// A zero-scale adapter (alpha 0) takes the un-adapted path, so its logits are bit-identical to no adapter (it is still validated). An adapter with all-zero factors but a live scale
    /// runs the per-expert MoE loop an active adapter forces, whose summation order differs from the grouped path: it is held to a bound, not to bit identity.
    /// </summary>
    [SkippableFact]
    public void NullZeroScaleAndZeroFactorAdapters_AreIdenticalToNoAdapter()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var gpu = Gpu(ptx, "base.gguf");
        var sites = Sites(gpu.Config, seed: 3);
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] none = GpuRun(gpu, ids, null);
        var zeroScale = Adapter("zero-scale", sites, alpha: 0f);
        // A bad zero-scale adapter is still refused: validation runs before the short-circuit.
        var badZero = Adapter("bad-zero", [new Site(0, "shared_expert.gate_proj", gpu.Config.HiddenSize, 8, new float[8 * Rank], new float[Rank * gpu.Config.HiddenSize])], alpha: 0f);
        Assert.Throws<LoraNotSupportedException>(() => gpu.Forward(ids, Pos(ids.Length), -1, null, badZero));
        var zeroFactors = Adapter("zero-factors", sites.Select(s => s with { A = new float[s.A.Length], B = new float[s.B.Length] }));
        Assert.Equal(none, GpuRun(gpu, ids, zeroScale));
        float[] zf = GpuRun(gpu, ids, zeroFactors);
        float scale = 1e-12f; foreach (float v in none) scale = MathF.Max(scale, MathF.Abs(v));
        Assert.True(MaxDiff(none, zf) <= 1e-5f * scale, $"zero-factor adapter moves the logits by {MaxDiff(none, zf):E3} (scale {scale:E3})");
        Assert.Equal(none, GpuRun(gpu, ids, null));     // no trace of the adapters left on the model
    }

    /// <summary>The BF16 stage-1 tmp is the default of this host (owner decision 2026-12-03); <c>DOTLLM_LORA_TMP</c> and the seam override it.</summary>
    [SkippableFact]
    public void DefaultStage1Tmp_IsBf16_UnlessTheEnvironmentOrSeamSaysOtherwise()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP") is not null, "DOTLLM_LORA_TMP is set in this environment");
        var gpu = Gpu(ptx, "base.gguf");
        var adapter = Adapter("tmp", Sites(gpu.Config, seed: 3));
        int[] ids = Ids.AsSpan(0, 12).ToArray();
        GpuRun(gpu, ids, adapter);
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Bf16, gpu.StagedLoraHook!.StorageEffective);
        gpu.LoraTmpBf16Override = false;
        GpuRun(gpu, ids, adapter);
        Assert.Equal(CudaMoeLoraHook.TmpStorage.F32, gpu.StagedLoraHook!.StorageEffective);
    }

    /// <summary>#2228: <c>DOTLLM_LORA_TMP=q8_0</c> selects the q8_0 stage-1 tmp on this host (the only one that honours it), sized by the q8_0 byte accounting (int8 per rank + an F16 scale per 32 ranks).</summary>
    [SkippableFact]
    public void Env_Q8_0_SelectsTheQ8Tmp_OnThisHost()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var env = new LoraTmpEnvScope("q8_0");
        var gpu = Gpu(ptx, "base.gguf");
        var adapter = Adapter("env-q8", Sites(gpu.Config, seed: 3));
        int[] ids = Ids.AsSpan(0, 12).ToArray();
        float[] logits = GpuRun(gpu, ids, adapter);
        var hook = gpu.StagedLoraHook!;
        long q8 = CudaMoeLoraHook.TmpBytesFor(ids.Length, Rank, CudaMoeLoraHook.TmpStorage.Q8_0), bf = CudaMoeLoraHook.TmpBytesFor(ids.Length, Rank, CudaMoeLoraHook.TmpStorage.Bf16);
        _out.WriteLine($"env q8_0: storage {hook.StorageEffective}, tmp capacity {hook.TmpCapacityBytes} B (q8_0 {q8}, BF16 {bf} for {ids.Length} rows), applied {hook.AppliedSites}");
        Assert.True(hook.AllowQ8Tmp);
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Q8_0, hook.StorageEffective);
        Assert.False(hook.TmpBf16Effective);
        Assert.True(hook.AppliedSites > 0 && logits.All(float.IsFinite));
        Assert.True(hook.TmpCapacityBytes >= q8 && hook.TmpCapacityBytes < bf, $"tmp capacity {hook.TmpCapacityBytes} B is not the q8_0 size ({q8} B; BF16 would be {bf} B)");
    }

    /// <summary>Targets outside the CPU model's contract are refused before any device work through the shared admission (LoraNotSupportedException: server 400 lora_not_supported), with the site named; the model is unharmed.</summary>
    [SkippableTheory]
    [InlineData("shared_expert.gate_proj")]
    [InlineData("attn_hyper_connection.input_mix_weight_gate")]   // not a mixer projection
    [InlineData("indexer.q_proj")]
    [InlineData("gate_proj")]
    [InlineData("mlp.experts.99.gate_proj")]
    [InlineData("lm_head")]
    public void UnsupportedTargets_AreRefusedByName(string proj)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var gpu = Gpu(ptx, "base.gguf");
        int hidden = gpu.Config.HiddenSize;
        var bad = Adapter("bad", [new Site(0, proj, hidden, 32, new float[32 * Rank], new float[Rank * hidden])]);
        int[] ids = Ids.AsSpan(0, 8).ToArray();
        var ex = Assert.Throws<LoraNotSupportedException>(() => gpu.RequireAdapterAcceptable(bad));
        Assert.Contains(proj, ex.Message);
        Assert.Throws<LoraNotSupportedException>(() => gpu.Forward(ids, Pos(ids.Length), -1, null, bad));
        float[] a = GpuRun(gpu, ids, null);
        Assert.Equal(a, GpuRun(Gpu(ptx, "base.gguf"), ids, null));     // the refused call changed nothing
    }

    /// <summary>A supported name on the wrong layer kind, a wrong factor shape and an out-of-range layer are refused with the site.</summary>
    [SkippableFact]
    public void WrongLayerKind_WrongShape_AndOutOfRangeLayer_AreRefused()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var gpu = Gpu(ptx, "base.gguf");
        var cfg = gpu.Config;
        int hidden = cfg.HiddenSize;
        Site S(int layer, string proj, int inDim, int outDim) => new(layer, proj, inDim, outDim, new float[outDim * Rank], new float[Rank * inDim]);
        var qsaOnGdn = Adapter("qsa-on-gdn", [S(0, "q_proj", hidden, 2 * cfg.NumAttentionHeads * cfg.HeadDim)]);
        Assert.Contains("Gated-DeltaNet layer", Assert.Throws<LoraNotSupportedException>(() => gpu.RequireAdapterAcceptable(qsaOnGdn)).Message);
        var wrongShape = Adapter("wrong-shape", [S(0, "out_proj", hidden + 1, hidden)]);
        Assert.Throws<LoraNotSupportedException>(() => gpu.RequireAdapterAcceptable(wrongShape));
        var outOfRange = Adapter("out-of-range", [S(cfg.NumLayers + 3, "q_proj", hidden, 2 * cfg.NumAttentionHeads * cfg.HeadDim)]);
        Assert.Throws<LoraNotSupportedException>(() => gpu.RequireAdapterAcceptable(outOfRange));
    }

    /// <summary>Each request of a ForwardBatch carries its own adapter (or none); each result equals that request run alone.</summary>
    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var gpu = Gpu(ptx, "base.gguf");
        var a1 = Adapter("b1", Sites(gpu.Config, 8)); var a2 = Adapter("b2", Sites(gpu.Config, 9));
        int[] ids1 = Ids.AsSpan(0, 12).ToArray(), ids2 = Ids.AsSpan(12, 12).ToArray();
        float[] Solo(int[] ids, ILoraAdapter? ad) => Rows(gpu.Forward(ids, Pos(ids.Length), -1, gpu.CreateKvCache(40), ad, mtpState: null, lastTokenLogitsOnly: true));
        float[] want1 = Solo(ids1, a1), want2 = Solo(ids2, a2), want3 = Solo(ids1, null);
        var res = ((IModel)gpu).ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = ids1, Positions = Pos(ids1.Length), KvCache = gpu.CreateKvCache(40), Adapter = a1, LastTokenLogitsOnly = true },
            new SequenceForwardRequest { TokenIds = ids2, Positions = Pos(ids2.Length), KvCache = gpu.CreateKvCache(40), Adapter = a2, LastTokenLogitsOnly = true },
            new SequenceForwardRequest { TokenIds = ids1, Positions = Pos(ids1.Length), KvCache = gpu.CreateKvCache(40), Adapter = null, LastTokenLogitsOnly = true },
        ], -1);
        Assert.Equal(want1, Rows(res[0])); Assert.Equal(want2, Rows(res[1])); Assert.Equal(want3, Rows(res[2]));
        Assert.NotEqual(want1, want3);
    }

    // ── #2252: shared expert, router, shared-expert gate and gated-residual mixers ──

    /// <summary>The #2252 sites of kind <paramref name="kind"/> on every layer (the head mixer once, at the model-level layer), factors pre-rounded to F16.</summary>
    private static List<Site> NewSites(ModelConfig cfg, int seed, string kind, float gain = 1f)
    {
        var rng = new Random(seed);
        float[] R(int n, float sc) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = F16((float)(rng.NextDouble() * 2 - 1) * sc); return a; }
        var (inDim, outDim) = Qwen4ExpLoraSites.Shape(cfg, kind)!.Value;
        var layers = kind.StartsWith("hyper_connection_mixer.", StringComparison.Ordinal) ? [Qwen4ExpLoraSites.HeadLayer] : Enumerable.Range(0, cfg.NumLayers).ToArray();
        return layers.Select(l => new Site(l, kind, inDim, outDim, R(outDim * Rank, 0.5f * gain), R(Rank * inDim, 0.5f * gain / MathF.Sqrt(inDim)))).ToList();
    }

    public static IEnumerable<object[]> NewKindsByPrecision()
    {
        foreach (var kind in Qwen4ExpLoraTests.NewKinds)
            foreach (bool compact in new[] { false, true })
                yield return [kind, compact];
    }

    /// <summary>
    /// Each new site kind alone (every layer): CUDA matches the CPU oracle's ADAPTER EFFECT (logits with the adapter minus logits without), with the hook having reached the site. The reference arm (F32 scratch,
    /// F32-activation delta kernel) is held to the usual bound; the compact arm (F16 mixer scratch, F16-activation kernel) compares effects with a looser fraction, because its base path already differs from the CPU's.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(NewKindsByPrecision))]
    public void NewSite_MatchesCpu_AndTheHookReachedIt(string kind, bool compact)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var cpu = Cpu("base.gguf");
        var gpu = Gpu(ptx, "base.gguf", precision: compact ? CudaQwen4ExpPrecision.Compact : CudaQwen4ExpPrecision.Reference);
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] cpuBase = CpuRun(cpu, ids, null);
        var adapter = Adapter($"new-{kind}", NewSites(cpu.Config, seed: 21, kind, gain: kind == "mlp.gate" ? 3f : (compact ? 6f : 1f)));   // the compact arm has a ~1e-2 absolute noise floor (BF16 residual, F16 scratch): a larger adapter keeps the effect above it
        float[] cpuAd = CpuRun(cpu, ids, adapter);
        float effect = MaxDiff(cpuBase, cpuAd);
        float[] gpuBase = GpuRun(gpu, ids, null), gpuAd = GpuRun(gpu, ids, adapter);
        long applied = gpu.StagedLoraHook!.AppliedSites;
        _out.WriteLine($"{kind} compact={compact}: CPU effect {effect:E3}, CUDA hook applications {applied}");
        Assert.True(effect > EffectMin, $"'{kind}': the adapter barely moves the CPU logits ({effect:E3}); parity would be vacuous");
        Assert.True(applied >= 1, $"'{kind}': the CUDA hook never reached the site");
        var cpuDelta = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray();
        var gpuDelta = gpuAd.Zip(gpuBase, (a, b) => a - b).ToArray();
        _out.WriteLine($"{kind} compact={compact}: max |effect diff| / effect = {MaxDiff(cpuDelta, gpuDelta) / effect:F4}");
        AssertClose(cpuDelta, gpuDelta, $"'{kind}' effect", effect, compact ? CompactEffectFrac : BfEffectFrac);
    }

    /// <summary>Every site (old and new) in one adapter, both arms, prefill and decode: CUDA matches the CPU oracle's adapter effect.</summary>
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void EveryNewSite_WithTheOldOnes_MatchesCpuEffect(bool decode, bool compact)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var cpu = Cpu("base.gguf");
        var gpu = Gpu(ptx, "base.gguf", precision: compact ? CudaQwen4ExpPrecision.Compact : CudaQwen4ExpPrecision.Reference);
        var sites = Sites(cpu.Config, seed: 31);
        int k = 0;
        foreach (var kind in Qwen4ExpLoraTests.NewKinds) sites.AddRange(NewSites(cpu.Config, seed: 40 + k++, kind, gain: 0.4f));
        var adapter = Adapter("everything", sites);
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] CpuSeq(ILoraAdapter? ad)
        {
            cpu.ResetSequenceState();
            float[] r = Rows(cpu.Forward(ids, Pos(T), -1, kvCache: null, ad));
            return decode ? r.Concat(Rows(cpu.Forward([3], [T], -1, kvCache: null, ad))).ToArray() : r;
        }
        float[] cpuBase = CpuSeq(null), cpuAd = CpuSeq(adapter);
        float[] gpuBase = GpuRun(gpu, ids, null, decode), gpuAd = GpuRun(gpu, ids, adapter, decode);
        float effect = MaxDiff(cpuBase, cpuAd);
        var cpuDelta = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray(); var gpuDelta = gpuAd.Zip(gpuBase, (a, b) => a - b).ToArray();
        _out.WriteLine($"everything decode={decode} compact={compact}: CPU effect {effect:E3}, hook applications {gpu.StagedLoraHook!.AppliedSites}, max |effect diff| / effect = {MaxDiff(cpuDelta, gpuDelta) / effect:F4}");
        Assert.True(effect > EffectMin);
        AssertClose(cpuDelta, gpuDelta, "everything effect", effect, compact ? CompactEffectFrac : BfEffectFrac);
    }

    private static readonly (CudaMoeLoraHook.Mutant Mutant, string[] Kinds)[] NewSiteMutants =
    [
        (CudaMoeLoraHook.Mutant.SkipShared, new[] { "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj" }),
        (CudaMoeLoraHook.Mutant.SkipSharedGateVector, new[] { "mlp.shared_expert_gate" }),
        (CudaMoeLoraHook.Mutant.SkipRouter, new[] { "mlp.gate" }),
        (CudaMoeLoraHook.Mutant.SkipHcDown, new[] { "attn_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_down", "hyper_connection_mixer.input_mix_weight_down" }),
        (CudaMoeLoraHook.Mutant.SkipHcUp, new[] { "attn_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.input_mix_weight_up", "hyper_connection_mixer.input_mix_weight_up" }),
        (CudaMoeLoraHook.Mutant.SkipHcInject, new[] { "attn_hyper_connection.block_inject_weight", "mlp_hyper_connection.block_inject_weight" }),
        (CudaMoeLoraHook.Mutant.SkipHeadMixer, new[] { "hyper_connection_mixer.input_mix_weight_down", "hyper_connection_mixer.input_mix_weight_up" }),
        (CudaMoeLoraHook.Mutant.SkipAttnHc, new[] { "attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.input_mix_weight_up", "attn_hyper_connection.block_inject_weight" }),
        (CudaMoeLoraHook.Mutant.SkipMlpHc, new[] { "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.block_inject_weight" }),
        (CudaMoeLoraHook.Mutant.DropScale, new[] { "mlp.shared_expert.down_proj", "mlp.gate", "attn_hyper_connection.input_mix_weight_up", "hyper_connection_mixer.input_mix_weight_down" }),
        (CudaMoeLoraHook.Mutant.WrongLayer, new[] { "mlp.shared_expert.up_proj", "mlp.gate", "mlp_hyper_connection.input_mix_weight_up" }),
    ];

    public static IEnumerable<object[]> NewSiteMutantsByPrecision()
    {
        for (int i = 0; i < NewSiteMutants.Length; i++)
            foreach (bool compact in new[] { false, true })
                yield return [i, compact];
    }

    /// <summary>
    /// The CUDA hook mutants of the new sites: each one drops (or mis-scales) exactly its sites, and must break CPU parity of the adapter EFFECT on an adapter that carries them (the adapter
    /// holds only the sites the mutant touches, so the effect compared against is theirs). Both arms: the reference arm (F32 tmp) against <see cref="MutantFrac"/>, and the COMPACT arm with the
    /// production-default BF16 stage-1 tmp against <see cref="CompactMutantFrac"/>, above the compact parity bound <see cref="CompactEffectFrac"/> the healthy runs must meet (#2252 review).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(NewSiteMutantsByPrecision))]
    public void NewSiteHookMutants_BreakParity(int mutantIndex, bool compact)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (mutant, kinds) = NewSiteMutants[mutantIndex];
        var cpu = Cpu("base.gguf"); var gpu = Gpu(ptx, "base.gguf", precision: compact ? CudaQwen4ExpPrecision.Compact : CudaQwen4ExpPrecision.Reference);
        if (compact) Skip.If(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP") is not null, "DOTLLM_LORA_TMP is set: the compact arm must run the production-default BF16 tmp");
        gpu.LoraTmpBf16Override = compact ? null : false;
        var sites = new List<Site>();
        int k = 0;
        foreach (var kind in kinds) sites.AddRange(NewSites(cpu.Config, seed: 60 + k++, kind, gain: kind == "mlp.gate" ? 3f : (compact ? 6f : 1f)));   // compact: the same gain as its parity test
        var adapter = Adapter("mut-new", sites);
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] cpuBase = CpuRun(cpu, ids, null), cpuAd = CpuRun(cpu, ids, adapter);
        float[] gpuBase = GpuRun(gpu, ids, null);
        float effect = MaxDiff(cpuBase, cpuAd);
        var cpuDelta = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray();
        float[] Delta(float[] ad) => ad.Zip(gpuBase, (a, b) => a - b).ToArray();
        float healthy = MaxDiff(cpuDelta, Delta(GpuRun(gpu, ids, adapter)));
        if (compact) Assert.True(gpu.StagedLoraHook!.TmpBf16Effective, "the compact arm did not run the BF16 stage-1 tmp");
        gpu.LoraMutation = mutant;
        float diff;
        try { diff = MaxDiff(cpuDelta, Delta(GpuRun(gpu, ids, adapter))); }
        finally { gpu.LoraMutation = CudaMoeLoraHook.Mutant.None; }
        float frac = compact ? CompactMutantFrac : MutantFrac;
        _out.WriteLine($"mutant {mutant} compact={compact} on [{string.Join(", ", kinds)}]: effect {effect:E3}; |effect diff| healthy {healthy:E3} ({healthy / effect:F4}), mutant {diff:E3} ({diff / effect:F4}); bar {frac:F2}");
        Assert.True(effect > EffectMin, $"mutant {mutant}: the adapter barely moves the CPU logits ({effect:E3})");
        if (compact) Assert.True(healthy <= CompactEffectFrac * effect + CompactAbsFloor + AbsTol, $"healthy compact run is outside its own parity bound: {healthy:E3} vs {CompactEffectFrac:P0} of {effect:E3} + {CompactAbsFloor:E1}");
        Assert.True(diff > frac * effect, $"mutant {mutant} survived: |effect diff| {diff:E3} <= {frac:P0} of the effect {effect:E3}");
    }

    /// <summary>The router and gated-residual shape / layer refusals match the CPU contract on CUDA, with the site named.</summary>
    [SkippableFact]
    public void NewSites_WrongShape_AreRefusedWithTheSite()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var gpu = Gpu(ptx, "base.gguf");
        var cfg = gpu.Config;
        Site S(int layer, string proj, int inDim, int outDim) => new(layer, proj, inDim, outDim, new float[outDim * Rank], new float[Rank * inDim]);
        var (dIn, dOut) = Qwen4ExpLoraSites.Shape(cfg, "attn_hyper_connection.input_mix_weight_down")!.Value;
        Assert.Contains("'attn_hyper_connection.input_mix_weight_down'", Assert.Throws<LoraNotSupportedException>(() =>
            gpu.RequireAdapterAcceptable(Adapter("hc-shape", [S(0, "attn_hyper_connection.input_mix_weight_down", dIn, dOut + 1)]))).Message);
        Assert.Contains("'mlp.gate'", Assert.Throws<LoraNotSupportedException>(() =>
            gpu.RequireAdapterAcceptable(Adapter("router-shape", [S(1, "mlp.gate", cfg.HiddenSize, cfg.Moe!.NumExperts + 1)]))).Message);
        Assert.Contains("model-level", Assert.Throws<LoraNotSupportedException>(() =>
            gpu.RequireAdapterAcceptable(Adapter("head-layer", [S(0, "hyper_connection_mixer.input_mix_weight_up", dOut, dIn)]))).Message);
    }

    /// <summary>Hook mutants (skip non-expert sites, wrong layer, dropped scale, skip everything) must each break CPU parity.</summary>
    [SkippableTheory]
    [InlineData(CudaMoeLoraHook.Mutant.SkipNonExpert)]
    [InlineData(CudaMoeLoraHook.Mutant.WrongLayer)]
    [InlineData(CudaMoeLoraHook.Mutant.DropScale)]
    [InlineData(CudaMoeLoraHook.Mutant.SkipAll)]
    [InlineData(CudaMoeLoraHook.Mutant.WrongExpert)]
    public void HookMutants_BreakParity(CudaMoeLoraHook.Mutant mutant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var cpu = Cpu("base.gguf"); var gpu = Gpu(ptx, "base.gguf");
        gpu.LoraMutation = mutant;
        gpu.LoraTmpBf16Override = false;
        // WrongExpert only moves the expert deltas, which are a few percent of the all-site effect (RTX 3060, 2026-12-05: 3.95e-2 of 2.05, so the
        // mutant survived the 10% bar): its adapter carries the expert sites alone, so the effect being compared against is the expert effect.
        var adapter = mutant == CudaMoeLoraHook.Mutant.WrongExpert
            ? Adapter("mut-experts", Sites(cpu.Config, seed: 3, keep: (_, proj) => proj.StartsWith("mlp.experts.", StringComparison.Ordinal)))
            : Adapter("mut", Sites(cpu.Config, seed: 3));
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] cpuBase = CpuRun(cpu, ids, null), cpuAd = CpuRun(cpu, ids, adapter), gpuAd = GpuRun(gpu, ids, adapter);
        float effect = MaxDiff(cpuBase, cpuAd), diff = MaxDiff(cpuAd, gpuAd);
        _out.WriteLine($"mutant {mutant}: |cuda - cpu| {diff:E3} vs effect {effect:E3}");
        Assert.True(diff > MutantFrac * effect, $"mutant {mutant} survived: |cuda - cpu| {diff:E3} <= {MutantFrac:P0} of the effect {effect:E3}");
    }

    // ── q8_0 stage-1 tmp (#2228) ──

    // RTX 3060 (2026-12-05, 73d9ad6c1), per-site effect relL2 vs the CPU oracle: F32 tmp 6e-5..3.1e-3, BF16 1.2e-3..3.4e-3, q8_0 3.0e-3..6.2e-3 (max at in_proj_qkv layer 1). Bound = 3x the worst healthy q8_0.
    private const double Q8EffectRelL2 = 0.02;

    private static double EffectRelL2(float[] cpuBase, float[] cpuAd, float[] gpuBase, float[] gpuAd)
    {
        var want = new float[cpuBase.Length]; var got = new float[cpuBase.Length];
        for (int i = 0; i < want.Length; i++) { want[i] = cpuAd[i] - cpuBase[i]; got[i] = gpuAd[i] - gpuBase[i]; }
        return RelL2(want, got);
    }

    /// <summary>
    /// Per-site table (#2228): the adapter's EFFECT (adapted minus base logits) on CUDA against the same effect on the CPU oracle, relL2, for each stage-1 tmp storage
    /// (F32, BF16, q8_0), one site at a time. The q8_0 column is bounded; all three are printed for the decision. The q8_0 run must also differ from BF16 (the option is not inert).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(SiteCases))]
    public void Stage1Tmp_PerSiteEffectRelL2_VsCpu_F32_Bf16_Q8(string site, bool gdn)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var cpu = Cpu("base.gguf"); var gpu = Gpu(ptx, "base.gguf");
        var cfg = cpu.Config;
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] cpuBase = CpuRun(cpu, ids, null), gpuBase = GpuRun(gpu, ids, null);
        bool expert = site.StartsWith("mlp.experts.", StringComparison.Ordinal);
        for (int layer = 0; layer < cfg.NumLayers; layer++)
        {
            bool layerIsGdn = cfg.HybridLayout!.LayerKind[layer] == HybridLayerKind.GatedDeltaNet;
            if (!expert && layerIsGdn != gdn) continue;
            if (expert && !(site.Contains(".3.") ? layer == 1 : layer == 2)) continue;
            var adapter = Adapter($"tmp-{layer}-{site}", Sites(cfg, seed: 40 + layer, experts: expert, keep: (l, p) => l == layer && p == site));
            float[] cpuAd = CpuRun(cpu, ids, adapter);
            double[] rel = new double[3]; float[][] outs = new float[3][];
            var modes = new[] { CudaMoeLoraHook.TmpStorage.F32, CudaMoeLoraHook.TmpStorage.Bf16, CudaMoeLoraHook.TmpStorage.Q8_0 };
            for (int m = 0; m < 3; m++)
            {
                gpu.LoraTmpStorageOverride = modes[m];
                outs[m] = GpuRun(gpu, ids, adapter);
                rel[m] = EffectRelL2(cpuBase, cpuAd, gpuBase, outs[m]);
            }
            gpu.LoraTmpStorageOverride = null;
            _out.WriteLine($"TABLE layer {layer} '{site}': effect relL2 vs CPU  F32 {rel[0]:E3}  BF16 {rel[1]:E3}  q8_0 {rel[2]:E3}  (CPU effect max {MaxDiff(cpuBase, cpuAd):E3})");
            Assert.True(rel[2] <= Q8EffectRelL2, $"layer {layer} '{site}': q8_0 tmp effect relL2 {rel[2]:E3} over {Q8EffectRelL2}");
            Assert.NotEqual(outs[1], outs[2]);
        }
    }

    /// <summary>All sites, prefill and prefill + decode, with the q8_0 stage-1 tmp: the logits stay within the same CPU-oracle bound as the BF16 default.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSites_Q8Tmp_MatchCpu(bool decode)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var cpu = Cpu("base.gguf"); var gpu = Gpu(ptx, "base.gguf");
        gpu.LoraTmpStorageOverride = CudaMoeLoraHook.TmpStorage.Q8_0;
        var adapter = Adapter("all-q8", Sites(cpu.Config, seed: 3));
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] CpuSeq(ILoraAdapter? ad)
        {
            cpu.ResetSequenceState();
            float[] r = Rows(cpu.Forward(ids, Pos(T), -1, kvCache: null, ad));
            return decode ? r.Concat(Rows(cpu.Forward([3], [T], -1, kvCache: null, ad))).ToArray() : r;
        }
        float[] cpuBase = CpuSeq(null), cpuAd = CpuSeq(adapter);
        float[] gpuAd = GpuRun(gpu, ids, adapter, decode);
        float effect = MaxDiff(cpuBase, cpuAd);
        _out.WriteLine($"all sites q8_0 tmp, decode={decode}: CPU effect {effect:E3}, hook applications {gpu.StagedLoraHook!.AppliedSites}");
        Assert.True(effect > EffectMin);
        AssertClose(cpuAd, gpuAd, "all sites, q8_0 tmp", effect, BfEffectFrac);
    }

    /// <summary>Kernel mutants of the q8_0 stage 1 (stored scale 1; truncation) must break the all-sites parity the healthy q8_0 run keeps.</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(2)]
    public void Q8Mutants_BreakParity(int mutant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var cpu = Cpu("base.gguf"); var gpu = Gpu(ptx, "base.gguf");
        gpu.LoraTmpStorageOverride = CudaMoeLoraHook.TmpStorage.Q8_0;
        var adapter = Adapter("q8-mut", Sites(cpu.Config, seed: 3));
        int T = 24; int[] ids = Ids.AsSpan(0, T).ToArray();
        float[] healthy = GpuRun(gpu, ids, adapter);
        gpu.StagedLoraHook!.Q8Mutant = mutant;
        float[] mutated = GpuRun(gpu, ids, adapter);
        float[] cpuBase = CpuRun(cpu, ids, null), cpuAd = CpuRun(cpu, ids, adapter);
        float effect = MaxDiff(cpuBase, cpuAd);
        float dHealthy = MaxDiff(cpuAd, healthy), dMutant = MaxDiff(cpuAd, mutated);
        _out.WriteLine($"q8 mutant {mutant}: |cuda - cpu| healthy {dHealthy:E3}, mutant {dMutant:E3}, effect {effect:E3}");
        Assert.NotEqual(healthy, mutated);
        Assert.True(dMutant > dHealthy, $"q8 mutant {mutant} did not move the logits away from the CPU oracle");
        if (mutant == 1) Assert.True(dMutant > MutantFrac * effect, $"scale mutant survived: {dMutant:E3} <= {MutantFrac:P0} of the effect {effect:E3}");
    }

    /// <summary>The q8_0 option is selectable by <c>DOTLLM_LORA_TMP=q8_0</c> (and by the seam), and its tmp is smaller than BF16's: the byte accounting of the hook.</summary>
    [Fact]
    public void Q8TmpBytes_AreSmallerThanBf16_ForEveryRank()
    {
        foreach (int rank in new[] { 1, 6, 16, 32, 33, 64, 128 })
        {
            long q8 = CudaKernels.LoraQ8TmpBytes(512, rank), bf = 512L * rank * 2;
            _out.WriteLine($"rank {rank}: 512 rows q8_0 {q8} B, BF16 {bf} B, F32 {2 * bf} B");
            Assert.True(q8 < bf || rank == 1, $"rank {rank}: q8_0 tmp {q8} B is not smaller than BF16 {bf} B");
        }
        Assert.Equal(512L * 6 + 512L * 2, CudaKernels.LoraQ8TmpBytes(512, 6));   // one scale per row-block plus the int8 quants, 16-byte aligned (512 * 2 is)
    }
}
