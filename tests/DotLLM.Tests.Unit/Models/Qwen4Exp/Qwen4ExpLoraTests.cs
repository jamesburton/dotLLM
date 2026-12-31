using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// #845: runtime LoRA on the Qwen4-Exp CPU path. The reference is the same checkpoint with the adapter MERGED into the weights
/// (<c>W' = W + (alpha / rank) * A B</c>, written into a second GGUF), so runtime == merged is an exact statement about the projection wiring:
/// every projection kind, the fused QSA <c>q | gate</c> output, the value-head-tiled GDN projections and the expert banks, with rank 6 and
/// non-square projections so a swapped A/B or a wrong dimension cannot cancel.
/// </summary>
public sealed unsafe class Qwen4ExpLoraTests : IDisposable
{
    private const int Rank = 6;
    private const float Alpha = 9f;                      // scale 1.5
    private static readonly Qwen4ExpReferenceFixture Fx = Qwen4ExpReferenceFixture.Load("tiny_model.json");

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-lora-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _d = [];

    public Qwen4ExpLoraTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        foreach (var x in _d) x.Dispose();
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    private (Qwen4ExpTransformerModel Model, ModelConfig Config) Load(string file, Func<string, float[], float[]>? edit = null)
    {
        string path = Path.Combine(_dir, file);
        if (!File.Exists(path)) File.WriteAllBytes(path, Qwen4ExpTinyGguf.Build(Fx, editTensor: edit));
        var (m, g, c) = ModelLoader.LoadFromGguf(path);
        _d.Add(g); _d.Add(m);
        return ((Qwen4ExpTransformerModel)m, c);
    }

    // ── adapter construction ──

    private static readonly Dictionary<string, string> TensorOf = new()
    {
        ["q_proj"] = "attn_q.weight", ["k_proj"] = "attn_k.weight", ["v_proj"] = "attn_v.weight", ["o_proj"] = "attn_output.weight",
        ["in_proj_qkv"] = "attn_qkv.weight", ["in_proj_z"] = "attn_gate.weight", ["in_proj_a"] = "ssm_alpha.weight",
        ["in_proj_b"] = "ssm_beta.weight", ["out_proj"] = "ssm_out.weight",
    };

    /// <summary>GGUF tensor of the #2252 sites: the shared expert, router, shared-expert gate and the gated-residual mixers (the head mixer has no <c>blk.</c> prefix).</summary>
    internal static string ExtraTensorOf(string proj) => proj switch
    {
        "mlp.shared_expert.gate_proj" => "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj" => "ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj" => "ffn_down_shexp.weight",
        "mlp.gate" => "ffn_gate_inp.weight",
        "mlp.shared_expert_gate" => "ffn_gate_inp_shexp.weight",
        _ when proj.StartsWith("hyper_connection_mixer.", StringComparison.Ordinal) => "output_hc_" + HcPart(proj),
        _ when proj.StartsWith("attn_hyper_connection.", StringComparison.Ordinal) => "hc_attn_" + HcPart(proj),
        _ when proj.StartsWith("mlp_hyper_connection.", StringComparison.Ordinal) => "hc_ffn_" + HcPart(proj),
        _ => throw new ArgumentException(proj),
    };

    private static string HcPart(string proj) => proj[(proj.IndexOf('.') + 1)..] switch
    {
        "input_mix_weight_down" => "down.weight", "input_mix_weight_up" => "up.weight", "block_inject_weight" => "inject.weight", _ => throw new ArgumentException(proj),
    };

    /// <summary>Every #2252 site kind: shared-expert gate / up / down, router, shared-expert gate vector, and each gated-residual mixer projection (attention-side, MoE-side, head).</summary>
    internal static readonly string[] NewKinds =
    [
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.gate", "mlp.shared_expert_gate",
        "attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.input_mix_weight_up", "attn_hyper_connection.block_inject_weight",
        "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.block_inject_weight",
        "hyper_connection_mixer.input_mix_weight_down", "hyper_connection_mixer.input_mix_weight_up",
    ];

    /// <summary>The #2252 sites of kind <paramref name="kind"/> on every layer (the head mixer once, at the model-level layer), factors scaled by <paramref name="gain"/>.</summary>
    private List<Site> NewSites(ModelConfig cfg, int seed, string kind, float gain = 1f)
    {
        var rng = new Random(seed);
        float[] R(int n, float sc) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * sc; return a; }
        var (inDim, outDim) = Qwen4ExpLoraSites.Shape(cfg, kind)!.Value;
        var layers = kind.StartsWith("hyper_connection_mixer.", StringComparison.Ordinal) ? [Qwen4ExpLoraSites.HeadLayer] : Enumerable.Range(0, cfg.NumLayers).ToArray();
        return layers.Select(l => new Site(l, kind, inDim, outDim, R(outDim * Rank, 0.5f * gain), R(Rank * inDim, 0.5f * gain / MathF.Sqrt(inDim)))).ToList();
    }

    private sealed record Site(int Layer, string Proj, int In, int Out, float[] A, float[] B);   // A [out, rank], B [rank, in]

    private List<Site> Sites(ModelConfig cfg, int seed, bool experts = true)
    {
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, nH = cfg.NumAttentionHeads, d = cfg.HeadDim;
        var gdn = cfg.GdnConfig!.Value;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState, vDim = gdn.NVHead * gdn.DState;
        var sites = new List<Site>();
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        void Add(int layer, string proj, int inDim, int outDim)
            => sites.Add(new Site(layer, proj, inDim, outDim, R(outDim * Rank, 0.5f), R(Rank * inDim, 0.5f / MathF.Sqrt(inDim))));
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

    private LoraAdapter Adapter(string name, IEnumerable<Site> sites)
    {
        var ad = new LoraAdapter(name, Rank, Alpha, sites.Select(s => s.Proj).Distinct().ToList());
        foreach (var s in sites)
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
                var parts = s.Proj.Split('.');                       // mlp.experts.{j}.{proj}
                expert = int.Parse(parts[2]);
                tensor = parts[3] switch { "gate_proj" => "ffn_gate_exps.weight", "up_proj" => "ffn_up_exps.weight", _ => "ffn_down_exps.weight" };
            }
            else tensor = TensorOf.TryGetValue(s.Proj, out var known) ? known : ExtraTensorOf(s.Proj);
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

    // ── helpers ──

    private static int[] Ids => Fx.I64("ids").Select(v => (int)v).ToArray();
    private static int[] Pos(int n, int start = 0) => Enumerable.Range(start, n).ToArray();
    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    private static float MaxRel(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float worst = 0, scale = 1e-12f;
        foreach (float v in a) scale = MathF.Max(scale, MathF.Abs(v));
        for (int i = 0; i < a.Length; i++) worst = MathF.Max(worst, MathF.Abs(a[i] - b[i]));
        return worst / scale;
    }

    // ── PEFT directory in Hugging Face layout (#2143) ──

    /// <summary>Grouped (HF) row/column order from the tiled (GGUF) one: HF position (k * r + j) * hd + d reads GGUF position (j * nk + k) * hd + d. The inverse of the converter, written as an explicit scatter.</summary>
    private static float[] ToHfRows(float[] m, int rows, int cols, int first, int nk, int r, int hd)
    {
        var o = (float[])m.Clone();
        for (int k = 0; k < nk; k++)
            for (int j = 0; j < r; j++)
                for (int d = 0; d < hd; d++)
                    Array.Copy(m, (first + (j * nk + k) * hd + d) * cols, o, (first + (k * r + j) * hd + d) * cols, cols);
        return o;
    }

    private static float[] ToHfCols(float[] m, int rows, int cols, int nk, int r, int hd)
    {
        var o = (float[])m.Clone();
        for (int row = 0; row < rows; row++)
            for (int k = 0; k < nk; k++)
                for (int j = 0; j < r; j++)
                    for (int d = 0; d < hd; d++)
                        o[row * cols + (k * r + j) * hd + d] = m[row * cols + (j * nk + k) * hd + d];
        return o;
    }

    /// <summary>
    /// The same adapter, written as a Hugging Face PEFT directory (HF value-head order: the GGUF-layout factors are permuted back) and loaded by <see cref="PeftAdapterLoader"/>, equals the merged-weights
    /// model on the Qwen4-Exp CPU path: confirms the GDN permutation end to end on a model with NKHead 2 != NVHead 4 (this fixture has NK == r, so the permutation is an involution here and the loader
    /// suite, with NK 2 / NV 6, is what pins its direction) and that the loaded adapter is accepted and applied by the model.
    /// </summary>
    [Fact]
    public void PeftDirectoryInHfLayout_EqualsMergedWeights_OnEveryGdnAndAttentionSite()
    {
        var (model, cfg) = Load("base.gguf");
        var sites = Sites(cfg, seed: 8);
        var (merged, _) = Load("merged-peft.gguf", Merge(sites));
        var gdn = cfg.GdnConfig!.Value;
        int nk = gdn.NKHead, r = gdn.NVHead / nk, dk = gdn.DState, vDim = gdn.NVHead * dk;

        string dir = Path.Combine(_dir, "peft");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
            System.Text.Json.JsonSerializer.Serialize(new { r = Rank, lora_alpha = Alpha, target_modules = new[] { "q_proj" }, task_type = "CAUSAL_LM", use_rslora = false, use_dora = false }));
        var b = new DotLLM.Tests.Unit.Models.SafeTensors.SafetensorsFixtureBuilder();
        foreach (var site in sites)
        {
            float[] loraA = site.B, loraB = site.A;   // PEFT lora_A [r, in] = dotLLM B, lora_B [out, r] = dotLLM A
            switch (site.Proj)
            {
                case "in_proj_qkv": loraB = ToHfRows(loraB, site.Out, Rank, 2 * nk * dk, nk, r, dk); break;
                case "in_proj_z": loraB = ToHfRows(loraB, site.Out, Rank, 0, nk, r, dk); break;
                case "in_proj_a": case "in_proj_b": loraB = ToHfRows(loraB, site.Out, Rank, 0, nk, r, 1); break;
                case "out_proj": loraA = ToHfCols(loraA, Rank, site.In, nk, r, dk); break;
            }
            string mod = site.Proj switch
            {
                "in_proj_qkv" or "in_proj_z" or "in_proj_a" or "in_proj_b" or "out_proj" => "linear_attn." + site.Proj,
                "q_proj" or "k_proj" or "v_proj" or "o_proj" => "self_attn." + site.Proj,
                _ => site.Proj,
            };
            string stem = $"base_model.model.model.layers.{site.Layer}.{mod}";
            b.AddFloat32($"{stem}.lora_A.weight", [Rank, site.In], loraA);
            b.AddFloat32($"{stem}.lora_B.weight", [site.Out, Rank], loraB);
        }
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        var loaded = PeftAdapterLoader.LoadFromDirectory("peft", dir, cfg);
        _d.Add(loaded);
        Assert.Equal(sites.Count, loaded.EnumerateWeights()!.Count);

        int T = Fx.Int("seq_len");
        var baseline = Rows(model.Forward(Ids, Pos(T), -1));
        var runtime = Rows(model.Forward(Ids, Pos(T), -1, kvCache: null, loaded));
        var reference = Rows(merged.Forward(Ids, Pos(T), -1));
        float rel = MaxRel(reference, runtime), effect = MaxRel(reference, baseline);
        Assert.True(effect > 0.05f, $"the adapter barely changes the logits ({effect:E3})");
        Assert.True(rel < 2e-3f * effect + 1e-4f, $"PEFT-loaded vs merged: {rel:E3} (adapter effect {effect:E3})");
    }

    // ── tests ──

    [Fact]
    public void Runtime_EqualsMergedWeights_OnEveryProjectionKind_AndDiffersFromTheBase()
    {
        var (model, cfg) = Load("base.gguf");
        var sites = Sites(cfg, seed: 3);
        var adapter = Adapter("all", sites);
        var (merged, _) = Load("merged.gguf", Merge(sites));
        int T = Fx.Int("seq_len");

        var baseline = Rows(model.Forward(Ids, Pos(T), -1));
        var runtime = Rows(model.Forward(Ids, Pos(T), -1, kvCache: null, adapter));
        var reference = Rows(merged.Forward(Ids, Pos(T), -1));

        float rel = MaxRel(reference, runtime);
        float effect = MaxRel(reference, baseline);
        Assert.True(effect > 0.05f, $"the adapter barely changes the logits ({effect:E3}): the comparison would not discriminate");
        Assert.True(rel < 2e-3f * effect + 1e-4f, $"runtime vs merged: {rel:E3} (adapter effect {effect:E3})");
        Assert.True(rel * 50 < effect, "runtime LoRA must be far closer to the merged model than the un-adapted model is");
    }

    [Fact]
    public void EachSiteKind_IsWiredIndependently()
    {
        // One site kind at a time: a kind that were silently skipped (or wired to the wrong projection) would equal the base instead of the merge.
        var (model, cfg) = Load("base.gguf");
        var all = Sites(cfg, seed: 4);
        int T = 24;
        var ids = Ids.AsSpan(0, T).ToArray();
        var baseline = Rows(model.Forward(ids, Pos(T), -1));
        foreach (var kind in all.Select(s => s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) ? "experts" : s.Proj).Distinct())
        {
            var subset = all.Where(s => (s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) ? "experts" : s.Proj) == kind).ToList();
            var (merged, _) = Load($"merged-{kind}.gguf", Merge(subset));
            var want = Rows(merged.Forward(ids, Pos(T), -1));
            var got = Rows(model.Forward(ids, Pos(T), -1, kvCache: null, Adapter($"one-{kind}", subset)));
            float effect = MaxRel(want, baseline);
            Assert.True(effect > 1e-4f, $"{kind}: merged equals base ({effect:E3}); the site is not exercised by this input");
            Assert.True(MaxRel(want, got) < 0.05f * effect + 1e-5f, $"{kind}: runtime {MaxRel(want, got):E3} vs effect {effect:E3}");
        }
    }

    [Fact]
    public void SwitchingAdaptersPerCall_LeavesNoTraceOnTheModel()
    {
        var (model, cfg) = Load("base.gguf");
        var a1 = Adapter("one", Sites(cfg, 5)); var a2 = Adapter("two", Sites(cfg, 6));
        int T = 20;
        var ids = Ids.AsSpan(0, T).ToArray();

        float[] Run(Qwen4ExpTransformerModel m, ILoraAdapter? ad) => Rows(m.Forward(ids, Pos(T), -1, kvCache: null, ad));
        var (fresh, _) = Load("base.gguf");
        var baseFresh = Run(fresh, null);
        var one = Run(model, a1);
        var two = Run(model, a2);
        var baseAgain = Run(model, null);
        var oneAgain = Run(model, a1);

        Assert.NotEqual(one, two);
        Assert.NotEqual(baseFresh, one);
        Assert.Equal(baseFresh, baseAgain);              // bit-identical: no adapter state leaked into the model
        Assert.Equal(one, oneAgain);
        var (f2, _) = Load("base.gguf"); // a separate fresh model with the second adapter alone gives the same logits as after switching
        Assert.Equal(two, Run(f2, a2));
    }

    [Fact]
    public void EngineInterface_RoutesTheAdapter_InsteadOfIgnoringIt()
    {
        // IModel's default Forward(..., adapter) silently ignores the adapter; this model must override it.
        var (model, cfg) = Load("base.gguf");
        var ad = Adapter("iface", Sites(cfg, 7));
        int T = 16;
        var ids = Ids.AsSpan(0, T).ToArray();
        var viaInterface = Rows(((IModel)model).Forward(ids, Pos(T), -1, null, ad));
        var direct = Rows(model.Forward(ids, Pos(T), -1, kvCache: null, ad));
        var plain = Rows(model.Forward(ids, Pos(T), -1));
        Assert.Equal(direct, viaInterface);
        Assert.NotEqual(plain, viaInterface);
    }

    [Fact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter()
    {
        var (model, cfg) = Load("base.gguf");
        var a1 = Adapter("b1", Sites(cfg, 8)); var a2 = Adapter("b2", Sites(cfg, 9));
        var ids1 = Ids.AsSpan(0, 12).ToArray(); var ids2 = Ids.AsSpan(12, 12).ToArray();
        float[] Solo(int[] ids, ILoraAdapter? ad)
        {
            using var st = model.CreateState();
            using var t = model.Forward(ids, Pos(ids.Length), -1, st, null, lastTokenLogitsOnly: true, ad);
            return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();
        }
        var want1 = Solo(ids1, a1); var want2 = Solo(ids2, a2);
        using var s1 = (Qwen4ExpSequenceState)model.CreateSequenceState()!; using var s2 = (Qwen4ExpSequenceState)model.CreateSequenceState()!;
        var res = model.ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = ids1, Positions = Pos(ids1.Length), KvCache = null!, GdnState = s1, Adapter = a1 },
            new SequenceForwardRequest { TokenIds = ids2, Positions = Pos(ids2.Length), KvCache = null!, GdnState = s2, Adapter = a2 },
        ], -1);
        try
        {
            Assert.Equal(want1, Rows2(res[0])); Assert.Equal(want2, Rows2(res[1]));
        }
        finally { foreach (var r in res) r.Dispose(); }
        Assert.NotEqual(want1, Solo(ids1, null));

        static float[] Rows2(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();
    }

    // ── #2252: shared expert, router, shared-expert gate and gated-residual mixers ──

    public static IEnumerable<object[]> NewKindData() => NewKinds.Select(k => new object[] { k });

    /// <summary>One new site kind at a time (every layer): the runtime adapter equals the same checkpoint with that kind's delta merged into its tensor, and differs from the base.</summary>
    [Theory]
    [MemberData(nameof(NewKindData))]
    public void NewSite_RuntimeEqualsMergedWeights_AndDiffersFromTheBase(string kind)
    {
        var (model, cfg) = Load("base.gguf");
        var sites = NewSites(cfg, seed: 21, kind);
        var (merged, _) = Load($"merged-{kind}.gguf", Merge(sites));
        int T = 24;
        var ids = Ids.AsSpan(0, T).ToArray();
        var baseline = Rows(model.Forward(ids, Pos(T), -1));
        var want = Rows(merged.Forward(ids, Pos(T), -1));
        var got = Rows(model.Forward(ids, Pos(T), -1, kvCache: null, Adapter($"one-{kind}", sites)));
        float effect = MaxRel(want, baseline), rel = MaxRel(want, got);
        Assert.True(effect > 1e-3f, $"{kind}: merged equals base ({effect:E3}); the site is not exercised by this input");
        Assert.True(rel < 2e-3f * effect + 1e-5f, $"{kind}: runtime vs merged {rel:E3} (adapter effect {effect:E3})");
    }

    [Fact]
    public void EveryNewSite_TogetherWithTheOldOnes_EqualsMergedWeights()
    {
        var (model, cfg) = Load("base.gguf");
        var sites = Sites(cfg, seed: 31);
        int k = 0;
        foreach (var kind in NewKinds) sites.AddRange(NewSites(cfg, seed: 40 + k++, kind, gain: 0.4f));
        var (merged, _) = Load("merged-everything.gguf", Merge(sites));
        int T = Fx.Int("seq_len");
        var baseline = Rows(model.Forward(Ids, Pos(T), -1));
        var want = Rows(merged.Forward(Ids, Pos(T), -1));
        var got = Rows(model.Forward(Ids, Pos(T), -1, kvCache: null, Adapter("everything", sites)));
        float effect = MaxRel(want, baseline), rel = MaxRel(want, got);
        Assert.True(effect > 0.05f, $"the adapter barely changes the logits ({effect:E3})");
        Assert.True(rel < 2e-3f * effect + 1e-4f, $"runtime vs merged: {rel:E3} (adapter effect {effect:E3})");
    }

    /// <summary>
    /// The router delta joins the logits BEFORE softmax / top-k, so it must be able to change which experts run: a delta applied after the selection (or dropped) would keep the base routing.
    /// This pins that the fixture adapter really flips a selection (otherwise the merged-weights equality could not tell a late delta from a right one), and that the merged model picks the same experts.
    /// </summary>
    [Fact]
    public void RouterDelta_ChangesTheSelectedExperts_LikeTheMergedRouter()
    {
        var (model, cfg) = Load("base.gguf");
        var sites = NewSites(cfg, seed: 22, "mlp.gate", gain: 3f);
        var (merged, _) = Load("merged-router-sel.gguf", Merge(sites));
        int T = 24;
        var ids = Ids.AsSpan(0, T).ToArray();
        int topK = cfg.Moe!.NumExpertsPerTok;

        int me = Environment.CurrentManagedThreadId;
        var picks = new List<int[]>();
        Qwen4ExpTransformerModel.RoutingTraceCallback cb = (layer, rows, k, assign) => { if (Environment.CurrentManagedThreadId == me) picks.Add(assign.ToArray()); };
        int[][] Run(Qwen4ExpTransformerModel m, ILoraAdapter? ad)
        {
            picks.Clear();
            var prev = Qwen4ExpTransformerModel.RoutingTrace;
            Qwen4ExpTransformerModel.RoutingTrace = cb;
            try { Rows(m.Forward(ids, Pos(T), -1, kvCache: null, ad)); } finally { Qwen4ExpTransformerModel.RoutingTrace = prev; }
            return picks.ToArray();
        }
        var baseSel = Run(model, null);
        var runSel = Run(model, Adapter("router", sites));
        var mergedSel = Run(merged, null);
        Assert.Equal(cfg.NumLayers, baseSel.Length);
        int flipped = 0;
        for (int l = 0; l < baseSel.Length; l++)
            for (int i = 0; i + topK <= baseSel[l].Length; i += topK)
                if (!baseSel[l].Skip(i).Take(topK).Order().SequenceEqual(runSel[l].Skip(i).Take(topK).Order())) flipped++;
        Assert.True(flipped > 0, "the router adapter changed no top-k set: the oracle could not tell a post-top-k delta from the right one");
        for (int l = 0; l < runSel.Length; l++) Assert.Equal(mergedSel[l], runSel[l]);   // the runtime router picks exactly the merged router's experts
    }

    [Fact]
    public void NewSites_WrongShape_WrongLayer_AreRejectedWithTheSite()
    {
        var (model, cfg) = Load("base.gguf");
        int T = 6;
        int[] ids = Ids.AsSpan(0, T).ToArray();
        var (sIn, sOut) = Qwen4ExpLoraSites.Shape(cfg, "mlp.shared_expert.up_proj")!.Value;
        Assert.Contains("layer 1 projection 'mlp.shared_expert.up_proj'", Assert.Throws<LoraNotSupportedException>(() =>
            model.Forward(ids, Pos(T), -1, null, OneSite(cfg, 1, "mlp.shared_expert.up_proj", sIn, sOut + 1))).Message);
        Assert.Contains("'mlp.gate'", Assert.Throws<LoraNotSupportedException>(() =>
            model.Forward(ids, Pos(T), -1, null, OneSite(cfg, 2, "mlp.gate", cfg.HiddenSize, cfg.Moe!.NumExperts + 1))).Message);
        var (dIn, dOut) = Qwen4ExpLoraSites.Shape(cfg, "attn_hyper_connection.input_mix_weight_down")!.Value;
        Assert.Contains("'attn_hyper_connection.input_mix_weight_down'", Assert.Throws<LoraNotSupportedException>(() =>
            model.Forward(ids, Pos(T), -1, null, OneSite(cfg, 0, "attn_hyper_connection.input_mix_weight_down", dIn, dOut + 1))).Message);
        // the head mixer is model level: a transformer layer does not own it, and the sentinel layer owns nothing else
        Assert.Contains("model-level", Assert.Throws<LoraNotSupportedException>(() =>
            model.Forward(ids, Pos(T), -1, null, OneSite(cfg, 0, "hyper_connection_mixer.input_mix_weight_up", dOut, dIn))).Message);
        Assert.Throws<LoraNotSupportedException>(() => model.Forward(ids, Pos(T), -1, null, OneSite(cfg, -1, "mlp.gate", cfg.HiddenSize, cfg.Moe!.NumExperts)));
        // the head mixer has no block-inject projection
        Assert.Throws<LoraNotSupportedException>(() => model.Forward(ids, Pos(T), -1, null, OneSite(cfg, -1, "hyper_connection_mixer.block_inject_weight", dIn, cfg.Qwen4Exp!.HyperConnectionCount)));
    }

    [Fact]
    public void ZeroScaleAdapter_OnTheNewSites_IsBitIdenticalToTheBase()
    {
        var (model, cfg) = Load("base.gguf");
        var sites = new List<Site>();
        int k = 0;
        foreach (var kind in NewKinds) sites.AddRange(NewSites(cfg, seed: 70 + k++, kind));
        var ad = new LoraAdapter("zero", Rank, 0f, sites.Select(x => x.Proj).Distinct().ToList());
        foreach (var x in sites)
        {
            nint a = LoraAdapter.AllocAligned(x.A.Length), b = LoraAdapter.AllocAligned(x.B.Length);
            x.A.AsSpan().CopyTo(new Span<float>((void*)a, x.A.Length)); x.B.AsSpan().CopyTo(new Span<float>((void*)b, x.B.Length));
            ad.AddLayerWeights(x.Layer, x.Proj, new LoraLayerWeights(a, b, x.In, x.Out));
        }
        _d.Add(ad);
        int T = 12;
        var ids = Ids.AsSpan(0, T).ToArray();
        var want = Rows(model.Forward(ids, Pos(T), -1));
        Assert.Equal(want, Rows(model.Forward(ids, Pos(T), -1, kvCache: null, ad)));
    }

    // ── rejection ──

    private LoraAdapter OneSite(ModelConfig cfg, int layer, string proj, int inDim, int outDim)
        => Adapter("bad", [new Site(layer, proj, inDim, outDim, new float[outDim * Rank], new float[Rank * inDim])]);

    [Theory]
    [InlineData("shared_expert.gate_proj")]                 // not the HF module name (mlp.shared_expert.gate_proj)
    [InlineData("indexer.q_proj")]
    [InlineData("attn_hyper_connection.input_mix_weight_gate")]   // not a mixer projection
    [InlineData("gate_proj")]                       // dense-FFN name: qwen4exp has no dense FFN
    [InlineData("mlp.experts.99.gate_proj")]        // expert index out of range
    [InlineData("mlp.experts.1.foo_proj")]
    [InlineData("lm_head")]
    public void UnsupportedTargets_AreRejectedBeforeAnyCompute(string proj)
    {
        var (model, cfg) = Load("base.gguf");
        var bad = OneSite(cfg, 0, proj, cfg.HiddenSize, 32);
        int T = 8;
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.Forward(Ids.AsSpan(0, T), Pos(T), -1, null, bad));
        Assert.Contains("not supported on qwen4exp", ex.Message);
        Assert.Contains(proj, ex.Message);
        // the rejected call advanced nothing: the model still computes the same thing as a fresh one
        var (fresh, _) = Load("base.gguf");
        Assert.Equal(Rows(fresh.Forward(Ids.AsSpan(0, T), Pos(T), -1)), Rows(model.Forward(Ids.AsSpan(0, T), Pos(T), -1)));
    }

    [Fact]
    public void WrongLayerKind_WrongShape_AndOutOfRangeLayer_AreRejectedWithTheSite()
    {
        var (model, cfg) = Load("base.gguf");
        int hidden = cfg.HiddenSize;
        var gdn = cfg.GdnConfig!.Value;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState;
        int T = 6;
        int[] ids = Ids.AsSpan(0, T).ToArray();

        var qsaOnGdn = OneSite(cfg, 0, "q_proj", hidden, 2 * cfg.NumAttentionHeads * cfg.HeadDim);
        Assert.Contains("Gated-DeltaNet layer", Assert.Throws<LoraNotSupportedException>(() => model.Forward(ids, Pos(T), -1, null, qsaOnGdn)).Message);

        var gdnOnQsa = OneSite(cfg, 3, "in_proj_qkv", hidden, convDim);
        Assert.Contains("QSA attention layer", Assert.Throws<LoraNotSupportedException>(() => model.Forward(ids, Pos(T), -1, null, gdnOnQsa)).Message);

        // the QSA q_proj is the FUSED q|gate projection: a plain nH*d-wide factor (what a generic adapter would carry) must not pass
        var unfused = OneSite(cfg, 3, "q_proj", hidden, cfg.NumAttentionHeads * cfg.HeadDim);
        Assert.Contains("does not match", Assert.Throws<LoraNotSupportedException>(() => model.Forward(ids, Pos(T), -1, null, unfused)).Message);

        var wrongIn = OneSite(cfg, 1, "out_proj", hidden, 5);
        Assert.Contains("layer 1 projection 'out_proj'", Assert.Throws<LoraNotSupportedException>(() => model.Forward(ids, Pos(T), -1, null, wrongIn)).Message);

        var oob = OneSite(cfg, cfg.NumLayers, "o_proj", cfg.NumAttentionHeads * cfg.HeadDim, hidden);
        Assert.Contains("layers", Assert.Throws<LoraNotSupportedException>(() => model.Forward(ids, Pos(T), -1, null, oob)).Message);
    }

    // ── shared admission (#2252 review): DoRA and Edge0 MoE sites in Qwen4ExpLoraContext.RequireAcceptable, before any state is touched ──

    /// <summary>
    /// The shared admission every qwen4exp host calls refuses DoRA and, on an Edge0 latent-MoE layer, ONLY the MoE sites (routed experts, shared expert, router, shared-expert gate),
    /// naming them; the same layer's gated-residual / attention sites and another layer's MoE sites stay admissible. Every refusal is the typed <see cref="LoraNotSupportedException"/>.
    /// </summary>
    [Fact]
    public void SharedAdmission_RefusesDora_AndAdmitsEveryMoeSiteOfAnEdge0Layer()
    {
        var (_, cfg) = Load("base.gguf");
        var (gIn, gOut) = Qwen4ExpLoraSites.Shape(cfg, "mlp.gate")!.Value;
        var (dIn, dOut) = Qwen4ExpLoraSites.Shape(cfg, "mlp_hyper_connection.input_mix_weight_down")!.Value;
        var router1 = OneSite(cfg, 1, "mlp.gate", gIn, gOut);
        // #2260: every MoE site of an Edge0 layer is applied by every host, so admission has no per-layer refusal any more
        Qwen4ExpLoraContext.RequireAcceptable(router1, cfg);
        Qwen4ExpLoraContext.RequireAcceptable(Adapter("ok", [new Site(1, "mlp_hyper_connection.input_mix_weight_down", dIn, dOut, new float[dOut * Rank], new float[Rank * dIn]),
                                                             new Site(2, "mlp.gate", gIn, gOut, new float[gOut * Rank], new float[Rank * gIn])]), cfg);
        // DoRA is refused by the shared admission (before any site check)
        var dora = new LoraAdapter("dora", Rank, Alpha, ["mlp.gate"]);
        nint a = LoraAdapter.AllocAligned(gOut * Rank), b = LoraAdapter.AllocAligned(Rank * gIn), m = LoraAdapter.AllocAligned(gOut);
        dora.AddLayerWeights(2, "mlp.gate", new LoraLayerWeights(a, b, gIn, gOut, MagnitudeHandle: m));
        _d.Add(dora);
        Assert.Contains("DoRA", Assert.Throws<LoraNotSupportedException>(() => Qwen4ExpLoraContext.RequireAcceptable(dora, cfg)).Message);
    }

    /// <summary>
    /// #2333 x #2260 (merge of #2384 and #2195): ONE adapter that carries Edge0 latent-MoE sites (router, routed experts at the latent width) AND the embedding / LM-head model sites is admitted whole
    /// by a host that applies both. Neither refusal may come back: the Edge0 MoE sites (dev) and the model sites (this branch) are both applied, so a refusal of either is a fault.
    /// Controls: the same adapter against a host that does not apply the model sites IS refused naming them (the model-site check is live), and the routed experts at the HIDDEN width
    /// are refused on an Edge0 model (the latent-width check is live).
    /// </summary>
    [Fact]
    public void SharedAdmission_AppliesEdge0MoeSites_AndModelSites_TogetherWithoutRefusing()
    {
        var (_, cfg) = Load("base.gguf");
        const int latent = 16;
        int hidden = cfg.HiddenSize, vocab = cfg.VocabSize, inter = cfg.Moe!.MoeIntermediateSize;
        var (gIn, gOut) = Qwen4ExpLoraSites.Shape(cfg, "mlp.gate")!.Value;
        var rng = new Random(77);
        float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * 0.1f; return a; }

        LoraAdapter Build(string name, int expertWidth)
        {
            var ad = new LoraAdapter(name, Rank, Alpha, ["mlp.gate", "mlp.experts.3.gate_proj", "mlp.experts.5.down_proj", LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite]);
            void Add(int layer, string proj, int inDim, int outDim)
            {
                nint a = LoraAdapter.AllocAligned(outDim * Rank), b = LoraAdapter.AllocAligned(Rank * inDim);
                R(outDim * Rank).AsSpan().CopyTo(new Span<float>((void*)a, outDim * Rank));
                R(Rank * inDim).AsSpan().CopyTo(new Span<float>((void*)b, Rank * inDim));
                ad.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
            }
            Add(1, "mlp.gate", gIn, gOut);
            Add(1, "mlp.experts.3.gate_proj", expertWidth, inter);
            Add(2, "mlp.experts.5.down_proj", inter, expertWidth);
            Add(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, vocab, hidden);
            Add(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, hidden, vocab);
            _d.Add(ad);
            return ad;
        }

        var both = Build("edge0+model", latent);
        Qwen4ExpLoraContext.RequireAcceptable(both, cfg, "test-host", latent, ModelSiteSupport.Both);   // must not throw

        var noModelSites = Assert.Throws<LoraNotSupportedException>(() => Qwen4ExpLoraContext.RequireAcceptable(both, cfg, "test-host", latent));
        Assert.Contains("embed_tokens", noModelSites.Message);
        var hiddenWidth = Build("edge0-hidden-width", hidden);
        Assert.Throws<LoraNotSupportedException>(() => Qwen4ExpLoraContext.RequireAcceptable(hiddenWidth, cfg, "test-host", latent, ModelSiteSupport.Both));
    }

    /// <summary>
    /// A refused adapter on an uncached position-0 forward leaves the model-owned sequence as it was (#2252 review: admission runs before the state reset): the base sequence it
    /// interrupted continues and equals the uninterrupted run.
    /// </summary>
    [Fact]
    public void RefusedAdapter_AtPositionZero_LeavesTheSequenceStateUntouched()
    {
        var (model, cfg) = Load("base.gguf");
        int T = 8;
        int[] ids = Ids.AsSpan(0, T).ToArray();
        model.ResetSequenceState();
        model.Forward(ids, Pos(T), -1).Dispose();
        var want = Rows(model.Forward([3], [T], -1));                 // the uninterrupted decode
        model.ResetSequenceState();
        model.Forward(ids, Pos(T), -1).Dispose();
        var bad = OneSite(cfg, 0, "lm_head", cfg.HiddenSize, 32);
        Assert.Throws<LoraNotSupportedException>(() => model.Forward(ids, Pos(T), -1, null, bad));   // a new sequence from position 0: would reset the state if it got that far
        Assert.Equal(want, Rows(model.Forward([3], [T], -1)));       // the base sequence continues
    }
}
