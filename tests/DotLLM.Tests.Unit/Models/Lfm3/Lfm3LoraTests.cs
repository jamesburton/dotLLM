using System.Runtime.InteropServices;
using Architecture = DotLLM.Core.Configuration.Architecture;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Lfm3;

/// <summary>
/// Runtime LoRA on the CPU LFM3 model (#2199): the shared site contract <see cref="Lfm3LoraSites"/>, against the same adapter MERGED into the F32 weights of an identical model.
/// Synthetic 4-layer fixture: 0 conv, 1 sliding attention (window 4), 2 conv, 3 global attention (rotary on the first 2 of 4 pairs), dense SwiGLU on every layer, sandwich norms, attn_gate on the attention layers.
/// </summary>
public sealed unsafe class Lfm3LoraTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-lfm3-lora-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _owned = [];

    public void Dispose()
    {
        foreach (var d in Enumerable.Reverse(_owned)) d.Dispose();
        if (Directory.Exists(_dir)) Directory.Delete(_dir, true);
    }

    internal const int H = 32, F = 64, Heads = 4, HeadDim = 8, KvHeads = 2, V = 48;

    internal static ModelConfig Config => ConfigFor(V);

    internal static ModelConfig ConfigFor(int vocab) => new()
    {
        Architecture = Architecture.Lfm3, HiddenSize = H, VocabSize = vocab, IntermediateSize = F, NumLayers = 4, NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim,
        MaxSequenceLength = 32, ShortConvCacheLength = 3, NormEpsilon = 1e-5f,
        HybridLayout = new()
        {
            LayerKind = [HybridLayerKind.ShortConv, HybridLayerKind.Attention, HybridLayerKind.ShortConv, HybridLayerKind.Attention],
            HeadCountKv = [0, KvHeads, 0, KvHeads], FeedForwardLength = [F, F, F, F],
        },
        PerLayerSlidingWindow = [null, 4, null, null],
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.NeoX),
        GlobalRoPEConfig = new RoPEConfig(Theta: 1_000_000f, DimensionCount: HeadDim, Type: RoPEType.NeoX),
    };

    // proj -> (GGUF tensor, in, out, layers)
    internal static readonly (string Proj, string Tensor, int In, int Out, int[] Layers)[] SiteTable =
    [
        (Lfm3LoraSites.InProj, "shortconv.in_proj", H, 3 * H, [0, 2]),
        (Lfm3LoraSites.OutProj, "shortconv.out_proj", H, H, [0, 2]),
        (Lfm3LoraSites.QProj, "attn_q", H, Heads * HeadDim, [1, 3]),
        (Lfm3LoraSites.KProj, "attn_k", H, KvHeads * HeadDim, [1, 3]),
        (Lfm3LoraSites.VProj, "attn_v", H, KvHeads * HeadDim, [1, 3]),
        (Lfm3LoraSites.OProj, "attn_output", Heads * HeadDim, H, [1, 3]),
        (Lfm3LoraSites.AttnGate, "attn_gate", H, Heads, [1, 3]),
        (Lfm3LoraSites.GateProj, "ffn_gate", H, F, [0, 1, 2, 3]),
        (Lfm3LoraSites.UpProj, "ffn_up", H, F, [0, 1, 2, 3]),
        (Lfm3LoraSites.DownProj, "ffn_down", F, H, [0, 1, 2, 3]),
    ];

    public static IEnumerable<object[]> SiteRank() => SiteTable.SelectMany(s => new[] { 3, 17 }.Select(r => new object[] { s.Proj, r }));

    internal static byte[] Build(Func<string, float[], float[]>? edit = null, bool q8Projections = false, int vocab = V, bool withHead = false)
    {
        var w = new GgufWriter();
        var rng = new Random(2199);
        void Add(string name, int[] shape, float? constant = null)
        {
            int n = shape.Aggregate(1, (a, b) => a * b);
            if (q8Projections && edit is null && shape.Length == 2 && !name.Contains("embd") && !name.Contains("conv.weight"))
            {
                // Packed Q8_0 base projections (34-byte blocks: f16 scale + 32 int8), random but fixed.
                int blocks = n / 32;
                byte[] q = new byte[blocks * 34];
                rng.NextBytes(q);
                for (int i = 0; i < blocks; i++) BitConverter.TryWriteBytes(q.AsSpan(i * 34, 2), BitConverter.HalfToInt16Bits((Half)0.0015f));
                w.AddTensor(name, shape, (uint)QuantizationType.Q8_0, q);
                return;
            }
            float[] values = Enumerable.Range(0, n).Select(_ => constant ?? (float)(rng.NextDouble() * 2 - 1) * 0.2f).ToArray();
            if (edit is not null) values = edit(name, values);
            w.AddTensor(name, shape, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
        }
        Add("token_embd.weight", [H, vocab]); Add("output_norm.weight", [H], 1f);
        w.AddTensor("rope_freqs.weight", [HeadDim / 2], (uint)QuantizationType.F32, MemoryMarshal.AsBytes<float>([1f, 1f, 1e30f, 1e30f]).ToArray());
        for (int l = 0; l < 4; l++)
        {
            string p = $"blk.{l}.";
            Add(p + "attn_norm.weight", [H], 1f); Add(p + "ffn_norm.weight", [H], 1f); Add(p + "post_attention_norm.weight", [H], 1f); Add(p + "post_ffw_norm.weight", [H], 1f);
            if (l % 2 == 0) { Add(p + "shortconv.in_proj.weight", [H, 3 * H]); Add(p + "shortconv.out_proj.weight", [H, H]); Add(p + "shortconv.conv.weight", [3, H]); }
            else
            {
                Add(p + "attn_q.weight", [H, Heads * HeadDim]); Add(p + "attn_k.weight", [H, KvHeads * HeadDim]); Add(p + "attn_v.weight", [H, KvHeads * HeadDim]); Add(p + "attn_output.weight", [Heads * HeadDim, H]);
                Add(p + "attn_q_norm.weight", [HeadDim], 1f); Add(p + "attn_k_norm.weight", [HeadDim], 1f); Add(p + "attn_gate.weight", [H, Heads]);
            }
            Add(p + "ffn_gate.weight", [H, F]); Add(p + "ffn_up.weight", [H, F]); Add(p + "ffn_down.weight", [F, H]);
        }
        if (withHead) Add("output.weight", [H, vocab]);   // model-site suites (#2334): an untied checkpoint (added LAST so the other tensors draw identical values tied or not)
        return w.Build();
    }

    private Lfm3TransformerModel Load(string name, Func<string, float[], float[]>? edit = null)
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, Build(edit));
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        var m = Lfm3TransformerModel.LoadFromGguf(gguf, Config);
        _owned.Add(m);
        return m;
    }

    private LoraAdapter MakeAdapter(int rank, float alpha, Func<int, string, bool> select, int seed = 2199)
    {
        var ad = new LoraAdapter("lfm3-test", rank, alpha, SiteTable.Select(s => s.Proj).ToArray());
        foreach (var s in SiteTable)
            foreach (int layer in s.Layers)
            {
                if (!select(layer, s.Proj)) continue;
                var rng = new Random(seed + layer * 101 + s.Proj.Sum(c => (int)c) % 997);
                nint a = LoraAdapter.AllocAligned((long)s.Out * rank), b = LoraAdapter.AllocAligned((long)rank * s.In);
                for (int i = 0; i < s.Out * rank; i++) ((float*)a)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.4f;
                for (int i = 0; i < rank * s.In; i++) ((float*)b)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.4f;
                ad.AddLayerWeights(layer, s.Proj, new LoraLayerWeights(a, b, s.In, s.Out));
            }
        _owned.Add(ad);
        return ad;
    }

    private static Func<int, string, bool> OnlySite(string proj) => (_, p) => p == proj;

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
                            for (int r = 0; r < ad.Rank; r++) acc += a[o * ad.Rank + r] * b[r * s.In + i];
                            values[o * s.In + i] += scale * acc;
                        }
                }
            return values;
        };
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }
    private static float MaxAbs(float[] a) => a.Max(MathF.Abs);
    private static float MaxDiff(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();
    private static float Tol(float[] reference) => 1e-5f + 1e-5f * MaxAbs(reference);

    private static readonly int[] Prompt = [1, 4, 7, 2, 9];
    private static readonly int[] PromptPos = [0, 1, 2, 3, 4];

    /// <summary>Cached prefill (5 rows, crosses the window of 4) then one decode token; all logits concatenated.</summary>
    private static float[] Run(Lfm3TransformerModel m, ILoraAdapter? adapter)
    {
        m.ResetSequenceState();
        using var kv = new SimpleKvCache(m.AttentionLayerCount, KvHeads, HeadDim, 32);
        var p = Rows(((IModel)m).Forward(Prompt, PromptPos, -1, kv, adapter));
        var d = Rows(((IModel)m).Forward([3], [5], -1, kv, adapter));
        return [.. p, .. d];
    }

    [Fact]
    public void ContractShapesMatchTheModelsRealProjections()
    {
        var m = Load("base.gguf");
        var cfg = Config;
        for (int l = 0; l < 4; l++)
        {
            var lw = m.LayerWeights[l];
            (string, (int, int)?, (int, int))[] expect =
            [
                (Lfm3LoraSites.GateProj, Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.GateProj), (lw.DenseGate.InDim, lw.DenseGate.OutDim)),
                (Lfm3LoraSites.UpProj, Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.UpProj), (lw.DenseUp.InDim, lw.DenseUp.OutDim)),
                (Lfm3LoraSites.DownProj, Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.DownProj), (lw.DenseDown.InDim, lw.DenseDown.OutDim)),
            ];
            foreach (var (name, got, actual) in expect) Assert.Equal(actual, got);
            if (l % 2 == 0)
            {
                Assert.Equal((lw.InProj.InDim, lw.InProj.OutDim), Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.InProj));
                Assert.Equal((lw.OutProj.InDim, lw.OutProj.OutDim), Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.OutProj));
                Assert.Null(Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.QProj));
            }
            else
            {
                var a = lw.Attn!;
                Assert.Equal((a.QInputDim, a.QOutputDim), Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.QProj));
                Assert.Equal((a.KInputDim, a.KOutputDim), Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.KProj));
                Assert.Equal((a.VInputDim, a.VOutputDim), Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.VProj));
                Assert.Equal((a.OInputDim, a.OOutputDim), Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.OProj));
                Assert.Equal((lw.AttnGate.InDim, lw.AttnGate.OutDim), Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.AttnGate));
                Assert.Null(Lfm3LoraSites.SiteShape(cfg, l, Lfm3LoraSites.InProj));
            }
        }
    }

    [Theory]
    [MemberData(nameof(SiteRank))]
    public void RuntimeMatchesMergedWeights_PrefillAndDecode(string proj, int rank)
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(rank, rank * 0.5f, OnlySite(proj));
        var merged = Load("merged.gguf", MergeEdit(ad));
        float[] baseline = Run(model, null), runtime = Run(model, ad), expected = Run(merged, null);
        float effect = MaxDiff(expected, baseline), err = MaxDiff(expected, runtime);
        output.WriteLine($"{proj} rank {rank}: effect {effect:E3}, runtime-vs-merged error {err:E3}, tol {Tol(expected):E3}");
        Assert.True(effect > 50 * Tol(expected), $"{proj} has no measurable effect ({effect:E3}); the oracle could not fail");
        Assert.True(err < Tol(expected), $"{proj}: runtime vs merged {err:E3} >= {Tol(expected):E3}");
        Assert.Equal(baseline, Run(model, null));
    }

    [Fact]
    public void AllSitesTogether_MatchMerged()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var merged = Load("merged.gguf", MergeEdit(ad));
        float[] baseline = Run(model, null), expected = Run(merged, null), runtime = Run(model, ad);
        output.WriteLine($"all sites: effect {MaxDiff(expected, baseline):E3}, error {MaxDiff(expected, runtime):E3}, tol {Tol(expected):E3}");
        Assert.True(MaxDiff(expected, runtime) < Tol(expected));
    }

    [Fact]
    public void NullAndZeroScaleAdaptersAreBitIdenticalToBase_AndSwitchingIsIsolated()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        Assert.Equal(baseline, Run(model, MakeAdapter(6, 0f, (_, _) => true)));
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        float[] ra = Run(model, a), rb = Run(model, b);
        Assert.True(MaxDiff(ra, rb) > 1e-3f && MaxDiff(ra, baseline) > 1e-3f);
        Assert.Equal(ra, Run(model, a));
        Assert.Equal(baseline, Run(model, null));
    }

    [Fact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter_WithItsOwnState()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        float[] withAd = Rows(((IModel)model).Forward(Prompt, PromptPos, -1, null, ad));
        model.ResetSequenceState();
        float[] baseline = Rows(((IModel)model).Forward(Prompt, PromptPos, -1, null, null));
        using var s1 = model.CreateSequenceState()!; using var s2 = model.CreateSequenceState()!;
        var rows = model.ForwardBatch(
        [
            new() { TokenIds = Prompt, Positions = PromptPos, KvCache = null!, SsmState = (ISsmState)s1, Adapter = ad },
            new() { TokenIds = Prompt, Positions = PromptPos, KvCache = null!, SsmState = (ISsmState)s2 },
        ], -1);
        Assert.Equal(withAd, Rows(rows[0]));
        Assert.Equal(baseline, Rows(rows[1]));
    }

    [Fact]
    public void StateAndKvAreNeverSharedAcrossAdaptersOrBase()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        float[] oneShot = Run(model, a);

        // base prefill (KV + state), then continue under an adapter: refused; the base continuation still works afterwards.
        model.ResetSequenceState();
        using (var kv = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32))
        {
            Rows(((IModel)model).Forward(Prompt, PromptPos, -1, kv, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [5], -1, kv, a));
            Rows(((IModel)model).Forward([3], [5], -1, kv, null));
        }
        // adapter prefill, then base / another adapter: refused; the same adapter continues bit-identically to the one-shot run.
        model.ResetSequenceState();
        using (var kv = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32))
        {
            Rows(((IModel)model).Forward(Prompt, PromptPos, -1, kv, a));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [5], -1, kv, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [5], -1, kv, b));
            Assert.Equal(oneShot.Skip(5 * V).ToArray(), Rows(((IModel)model).Forward([3], [5], -1, kv, a)));
        }
        // Caller-threaded state: guarded independently of the KV cache; a restart at position 0 drops the stale history.
        using var s = model.CreateSequenceState()!;
        var ss = (ISsmState)s;
        using (var kv = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32))
            Rows(model.ForwardBatch([new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv, SsmState = ss, Adapter = a }], -1)[0]);
        using (var freshKv = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32))
            Assert.Throws<LoraStateConflictException>(() => model.ForwardBatch([new() { TokenIds = new[] { 3 }, Positions = new[] { 5 }, KvCache = freshKv, SsmState = ss, Adapter = b }], -1));
        using var kv2 = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32);
        float[] restarted = Rows(model.ForwardBatch([new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv2, SsmState = ss, Adapter = b }], -1)[0]);
        using var s3 = model.CreateSequenceState()!; using var kv3 = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32);
        float[] fresh = Rows(model.ForwardBatch([new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv3, SsmState = (ISsmState)s3, Adapter = b }], -1)[0]);
        Assert.Equal(fresh, restarted);
        // A cloned state carries its owner: a base-owned clone cannot be continued under an adapter.
        using var baseState = model.CreateSequenceState()!;
        using (var kv4 = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32))
            Rows(model.ForwardBatch([new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv4, SsmState = (ISsmState)baseState }], -1)[0]);
        using var clone = ((Lfm2ConvStateCache)baseState).Clone();
        using var kv5 = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32);
        Assert.Throws<LoraStateConflictException>(() => model.ForwardBatch([new() { TokenIds = new[] { 3 }, Positions = new[] { 5 }, KvCache = kv5, SsmState = clone, Adapter = a }], -1));
    }

    [Fact]
    public void OwnershipGuardMutant_LetsTheDefectThrough()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true);
        model.LoraMut = Lfm3TransformerModel.LoraMutantCpu.NoOwnershipGuard;
        model.ResetSequenceState();
        using var kv = new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, 32);
        Rows(((IModel)model).Forward(Prompt, PromptPos, -1, kv, null));
        Assert.Null(Record.Exception(() => ((IModel)model).Forward([3], [5], -1, kv, a)));   // the real guard refuses exactly this
    }

    [Theory]
    [InlineData("SkipConv")]
    [InlineData("SkipAttention")]
    [InlineData("SkipAttnGate")]
    [InlineData("SkipDense")]
    [InlineData("WrongLayer")]
    public void Mutants_MustFailTheMergedOracle(string mutantName)
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var merged = Load("merged.gguf", MergeEdit(ad));
        float[] expected = Run(merged, null);
        Assert.True(MaxDiff(expected, Run(model, ad)) < Tol(expected));   // control
        var mutant = Enum.Parse<Lfm3TransformerModel.LoraMutantCpu>(mutantName);
        model.LoraMut = mutant;
        float err = MaxDiff(expected, Run(model, ad));
        output.WriteLine($"{mutant}: error {err:E3} vs tol {Tol(expected):E3}");
        Assert.True(err > 10 * Tol(expected), $"mutant {mutant} survived: error {err:E3}");
    }

    [Fact]
    public void Admission_RefusesEverythingWithoutASite_NamingIt_AndChangesNothing()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        LoraAdapter One(int layer, string proj, int inDim, int outDim, LoraRegion region = LoraRegion.Any)
        {
            var ad = new LoraAdapter("bad", 2, 2f, [proj]);
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * 2), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim), region);
            _owned.Add(ad);
            return ad;
        }
        var cases = new (LoraAdapter Ad, string Names)[]
        {
            (One(0, "q_proj", H, Heads * HeadDim), "layer 0 'q_proj'"),              // attention site on a conv layer
            (One(1, "in_proj", H, 3 * H), "layer 1 'in_proj'"),                      // conv site on an attention layer
            (One(0, "attn_gate", H, Heads), "layer 0 'attn_gate'"),
            (One(1, "q_proj", H - 1, Heads * HeadDim), "factors"),                   // wrong shape
            (One(9, "gate_proj", H, F), "the model has 4 layers"),
            (One(0, "mlp.experts.0.gate_proj", H, F), "no such site"),               // a MoE site on a dense model
            (One(0, "router", H, 2), "no such site"),
            (One(1, "q_proj", H, Heads * HeadDim, LoraRegion.Decoder), "region-scoped"),
        };
        foreach (var (ad, names) in cases)
        {
            var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(ad));
            Assert.Contains(names, ex.Message);
            Assert.Throws<LoraNotSupportedException>(() => ((IModel)model).Forward([1], [0], -1, null, ad));
        }
        Assert.Equal(baseline, Run(model, null));
        Assert.True(model.SupportsRuntimeLora);
    }

    /// <summary>
    /// The KV guard on its own: a FRESH (unbound) conv state at position &gt; 0 cannot refuse anything, so continuing an adapter-written KV cache under the base model (or a
    /// base-written one under an adapter) must be refused by the KV binding itself. (In <see cref="StateAndKvAreNeverSharedAcrossAdaptersOrBase"/> every KV case also carries a
    /// same-owner conv state that throws first, so deleting the KV bind survived it.) The same adapter continuing with a fresh state is the control: it is accepted.
    /// </summary>
    [Fact]
    public void KvGuard_RefusesAForeignKv_EvenWithAFreshUnboundState()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        SimpleKvCache NewKv() => new(model.AttentionLayerCount, KvHeads, HeadDim, 32);
        void Prefill(DotLLM.Core.Attention.IKvCache kv, ILoraAdapter? ad)
        {
            using var s = model.CreateSequenceState()!;
            Rows(model.ForwardBatch([new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv, SsmState = (ISsmState)s, Adapter = ad }], -1)[0]);
        }
        void Continue(DotLLM.Core.Attention.IKvCache kv, ILoraAdapter? ad)
        {
            using var fresh = model.CreateSequenceState()!;
            Rows(model.ForwardBatch([new() { TokenIds = new[] { 3 }, Positions = new[] { 5 }, KvCache = kv, SsmState = (ISsmState)fresh, Adapter = ad }], -1)[0]);
        }

        using (var kv = NewKv())
        {
            Prefill(kv, a);
            var ex = Assert.Throws<LoraStateConflictException>(() => Continue(kv, null));
            Assert.Contains("KV cache", ex.Message);
            Continue(kv, a);   // control: the same adapter continues (the fresh state is not what refuses)
        }
        using (var kv = NewKv())
        {
            Prefill(kv, null);
            var ex = Assert.Throws<LoraStateConflictException>(() => Continue(kv, a));
            Assert.Contains("KV cache", ex.Message);
            Continue(kv, null);
        }
    }

    /// <summary>An adapter that gains an entry after it was admitted is validated again (the admission cache is keyed on the instance AND its entry count).</summary>
    [Fact]
    public void AnAdapterMutatedAfterAdmission_IsValidatedAgain()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, OnlySite(Lfm3LoraSites.QProj));
        model.RequireAdapterAcceptable(a);
        a.AddLayerWeights(0, Lfm3LoraSites.QProj, new LoraLayerWeights(LoraAdapter.AllocAligned(32 * 4), LoraAdapter.AllocAligned(4 * 32), 32, 32));   // layer 0 is a conv layer
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(a));
        Assert.Contains("layer 0", ex.Message);
    }

    /// <summary>
    /// <see cref="Lfm2ConvStateCache"/> bookkeeping with <see cref="LoraOwnership"/> directly (no model): bind, refuse a foreign continuation, restart, clone carries the
    /// owner, reset clears it. The model-level guards are in <see cref="StateAndKvAreNeverSharedAcrossAdaptersOrBase"/> here and in <c>Lfm2LoraTests</c> for LFM2.
    /// </summary>
    [Fact]
    public void Lfm2ConvStateCache_OwnershipBookkeeping()
    {
        var (state, a) = (new Lfm2ConvStateCache(2, 2, 8), new object());
        Assert.False(LoraOwnership.Bind(state, a, continuing: false, hasHistory: true, "state"));
        Assert.Throws<LoraStateConflictException>(() => LoraOwnership.Bind(state, null, continuing: true, hasHistory: true, "state"));
        Assert.True(LoraOwnership.Bind(state, null, continuing: false, hasHistory: true, "state"));   // restart: stale, caller resets
        using var copy = state.Clone();
        Assert.Equal(LoraOwnership.Get(state), LoraOwnership.Get(copy));
        state.Reset();
        Assert.False(LoraOwnership.Get(state).Bound);
        state.Dispose();
    }
}
