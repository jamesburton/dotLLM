using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Runtime LoRA on the embedding encoders, CPU (#2163): BERT, nomic-bert (fused <c>attn_qkv</c>, SwiGLU) and EmbeddingGemma (a bidirectional Gemma 3 tower served by <see cref="TransformerModel"/>).
/// The oracle is the SAME checkpoint with <c>(alpha / rank) A B</c> merged into the F32 base weights (<see cref="SyntheticEncoderGguf.MergeTransform"/>), compared on the hidden states
/// and the pooled embeddings. Fixtures are non-degenerate: every site of every layer adapted, non-square projections (FFN width 128 vs hidden 64; Gemma q/o width 512), a rank
/// that does not divide anything (5) and one above the old Vulkan cap of 32 (40), alpha != rank.
/// </summary>
public sealed class EncoderLoraTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-enc-lora-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _owned = [];
    private int _n;

    public EncoderLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        foreach (var d in _owned) d.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ }
    }

    public static IEnumerable<object[]> Flavours() =>
    [
        [nameof(SyntheticEncoderGguf.Bert)],
        [nameof(SyntheticEncoderGguf.NomicBert)],
        [nameof(SyntheticEncoderGguf.GemmaEmbedding)],
    ];

    internal static SyntheticEncoderGguf.Dims DimsOf(string name) => name switch
    {
        nameof(SyntheticEncoderGguf.Bert) => SyntheticEncoderGguf.Bert,
        nameof(SyntheticEncoderGguf.NomicBert) => SyntheticEncoderGguf.NomicBert,
        _ => SyntheticEncoderGguf.GemmaEmbedding,
    };

    private IModel Load(SyntheticEncoderGguf.Dims d, Func<string, float[], float[]>? transform = null, int threads = 1)
    {
        string path = Path.Combine(_dir, $"enc{_n++}.gguf");
        SyntheticEncoderGguf.Write(path, d, transform: transform);
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var model = ModelLoader.CreateCpuModelFromGguf(gguf, config, new ThreadingConfig(threads, threads));
        _owned.Add((IDisposable)model);
        return model;
    }

    private static readonly int[][] Docs =
    [
        [3, 7, 11, 5, 9, 14, 2],
        [20, 4, 33, 17],
        [8, 8, 29, 41, 6, 12, 19, 25, 30, 2, 5],
        [44, 1],
    ];

    private static unsafe float[] Hidden(IEmbeddingModel m, int[] tokens, ILoraAdapter? adapter)
    {
        var pos = Enumerable.Range(0, tokens.Length).ToArray();
        using var t = m.ForwardHidden(tokens, pos, 0, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, tokens.Length * m.GetHiddenSize()).ToArray();
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        return Math.Sqrt(num / den);
    }

    [Theory]
    [MemberData(nameof(Flavours))]
    public void Adapter_MatchesTheMergedWeightsOracle_OnEverySite_AtEveryRank(string flavour)
    {
        var d = DimsOf(flavour);
        var baseModel = (IEmbeddingModel)Load(d);
        foreach (int rank in new[] { 5, 40 })
        {
            using var adapter = SyntheticEncoderGguf.BuildAdapter(d, rank, alpha: 1.5f * rank + 1, seed: 7u + (uint)rank);
            var merged = (IEmbeddingModel)Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d));
            var adapted = (IEmbeddingModel)Load(d);
            foreach (var doc in Docs)
            {
                var want = Hidden(merged, doc, null);
                var got = Hidden(adapted, doc, adapter);
                var baseline = Hidden(baseModel, doc, null);
                double err = RelL2(got, want), moved = RelL2(baseline, want);
                _out.WriteLine($"{flavour} rank {rank} len {doc.Length}: adapted-vs-merged relL2 {err:E2}; base-vs-merged relL2 {moved:E2}");
                Assert.True(moved > 0.05, $"the adapter must move the output (relL2 {moved:E2}); a fixture that cannot distinguish skipping from applying proves nothing");
                Assert.True(err < 5e-6, $"{flavour} rank {rank}: adapted vs merged relL2 {err:E2}");   // measured 2e-7 .. 5e-7
            }
        }
    }

    /// <summary>
    /// Per-site rank and scale (#2172) on the encoder hosts: sites of ranks 2 / 5 / 9 with their own llama.cpp scales (alpha / site rank) must match the merged-weights oracle built from each
    /// site's own rank and scale. The wrong merge (every site at the adapter-level rank and scale) must be visibly different, or the fixture could not tell the two apart.
    /// </summary>
    [Theory]
    [MemberData(nameof(Flavours))]
    public void MixedRankAdapter_MatchesThePerSiteMergedOracle_AndNotTheUniformOne(string flavour)
    {
        var d = DimsOf(flavour);
        using var adapter = SyntheticEncoderGguf.BuildAdapter(d, 9, alpha: 10f, seed: 33u,
            siteRankOf: (layer, proj) => proj switch { "q_proj" => 2, "down_proj" when layer == 1 => 9, _ => 5 });
        Assert.Equal(9, adapter.Rank);
        var merged = (IEmbeddingModel)Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d));
        var wrongMerge = (IEmbeddingModel)Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d, perSite: false));
        var model = (IEmbeddingModel)Load(d);
        double err = Docs.Max(doc => RelL2(Hidden(model, doc, adapter), Hidden(merged, doc, null)));
        double wrong = Docs.Max(doc => RelL2(Hidden(model, doc, adapter), Hidden(wrongMerge, doc, null)));
        _out.WriteLine($"{flavour} mixed rank: adapted vs per-site merged {err:E2}; adapted vs uniform (wrong) merge {wrong:E2}");
        Assert.True(err < 5e-6, $"{flavour}: adapted vs per-site merged relL2 {err:E2}");
        Assert.True(wrong > 1e-3, $"{flavour}: the uniform merge is indistinguishable from the per-site one (relL2 {wrong:E2}); the fixture proves nothing");
    }

    /// <summary>
    /// Every hook class has a mutant (a deliberately wrong hook) that the merged-weights comparison must detect: the same assertion that passes on the real hooks has to FAIL on each defect.
    /// </summary>
    [Theory]
    [InlineData(nameof(SyntheticEncoderGguf.Bert))]
    [InlineData(nameof(SyntheticEncoderGguf.NomicBert))]
    public void EachHookClass_HasAMutantTheMergedWeightsComparisonDetects(string flavour)
    {
        var d = DimsOf(flavour);
        using var adapter = SyntheticEncoderGguf.BuildAdapter(d, 5, 9f, seed: 21);
        var merged = (IEmbeddingModel)Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d));
        var model = (BertEncoderModel)Load(d);
        double Worst() => Docs.Max(doc => RelL2(Hidden(model, doc, adapter), Hidden(merged, doc, null)));
        double good = Worst();
        Assert.True(good < 5e-6, $"unmutated relL2 {good:E2}");
        foreach (var mut in Enum.GetValues<BertEncoderModel.LoraMutant>().Where(m => m != BertEncoderModel.LoraMutant.None))
        {
            model.Mut = mut;
            try
            {
                double bad = Worst();
                _out.WriteLine($"{flavour} mutant {mut}: relL2 {bad:E2} (unmutated {good:E2})");
                Assert.True(bad > 1e-3, $"mutant {mut} was NOT detected: relL2 {bad:E2}");
            }
            finally { model.Mut = BertEncoderModel.LoraMutant.None; }
        }
    }

    [Theory]
    [MemberData(nameof(Flavours))]
    public void NullAndZeroScaleAdapters_AreBitIdenticalToTheBase(string flavour)
    {
        var d = DimsOf(flavour);
        var model = (IEmbeddingModel)Load(d);
        using var adapter = SyntheticEncoderGguf.BuildAdapter(d, 5, 8f, seed: 3);
        using var zeroAlpha = SyntheticEncoderGguf.BuildAdapter(d, 5, 0f, seed: 3);
        foreach (var doc in Docs)
        {
            var baseline = Hidden(model, doc, null);
            Assert.Equal(baseline, Hidden(model, doc, null));
            Assert.Equal(baseline, Hidden(model, doc, new ScaledLoraAdapter(adapter, 0f)));
            Assert.Equal(baseline, Hidden(model, doc, zeroAlpha));
        }
        // and the adapter is not sticky: after an adapted call the base path is the base again
        var adaptedOnce = Hidden(model, Docs[0], adapter);
        Assert.NotEqual(Hidden(model, Docs[0], null), adaptedOnce);
        Assert.Equal(Hidden(model, Docs[0], null), Hidden(model, Docs[0], null));
    }

    [Theory]
    [MemberData(nameof(Flavours))]
    public unsafe void PooledBatch_UnderAnAdapter_EqualsOneAtATime_AndTheMergedModel(string flavour)
    {
        var d = DimsOf(flavour);
        using var adapter = SyntheticEncoderGguf.BuildAdapter(d, 5, 9f, seed: 11);
        var adapted = (IEmbeddingModel)Load(d, threads: 4);
        var merged = (IEmbeddingModel)Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d), threads: 4);
        int h = SyntheticEncoderGguf.Hidden;
        var pooling = adapted.DeclaredPoolingType ?? PoolingType.Mean;
        var got = new float[Docs.Length][];
        var want = new float[Docs.Length][];
        adapted.ForwardHiddenForPooling(Docs, pooling, (i, rows) => got[i] = Pool(rows, h, pooling), 0, adapter);
        merged.ForwardHiddenForPooling(Docs, pooling, (i, rows) => want[i] = Pool(rows, h, pooling), 0, null);
        for (int i = 0; i < Docs.Length; i++)
        {
            var single = Pool(Hidden(adapted, Docs[i], adapter), h, pooling);
            Assert.Equal(single, got[i]);                    // batched workers == one at a time, bit for bit
            Assert.True(RelL2(got[i], want[i]) < 5e-6, $"{flavour} doc {i}: pooled adapted vs merged {RelL2(got[i], want[i]):E2}");
        }
    }

    private static float[] Pool(ReadOnlySpan<float> rows, int h, PoolingType pooling)
    {
        int n = rows.Length / h;
        var v = new float[h];
        switch (pooling)
        {
            case PoolingType.Cls: rows[..h].CopyTo(v); break;
            case PoolingType.Last: rows.Slice((n - 1) * h, h).CopyTo(v); break;
            default:
                for (int t = 0; t < n; t++) for (int i = 0; i < h; i++) v[i] += rows[t * h + i] / n;
                break;
        }
        return v;
    }

    /// <summary>The encoders' own whole-adapter admission (<see cref="EncoderLoraAdmission"/>); EmbeddingGemma on the CPU is the dense host's (<c>TransformerModel</c>) existing admission.</summary>
    [Theory]
    [InlineData(nameof(SyntheticEncoderGguf.Bert))]
    [InlineData(nameof(SyntheticEncoderGguf.NomicBert))]
    public void Admission_NamesEverySiteTheModelCannotApply(string flavour)
    {
        var d = DimsOf(flavour);
        var model = Load(d);
        Assert.True(model.SupportsRuntimeLora);
        using var ok = SyntheticEncoderGguf.BuildAdapter(d, 4, 4f, 1);
        LoraAdmission.EnsureSupported(model, ok);   // accepted whole

        using var bad = new LoraAdapter("bad", 1, 1f, ["x"]);
        bad.AddLayerWeights(0, "q_proj", Rank1(64, 64));                                           // fine
        bad.AddLayerWeights(1, "mlp.experts.0.gate_proj", Rank1(64, 64));                          // no such site
        bad.AddLayerWeights(SyntheticEncoderGguf.Layers + 3, "q_proj", Rank1(64, 64));             // layer outside the model
        bad.AddLayerWeights(2, "up_proj", Rank1(64, 7));                                           // wrong width
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, bad));
        Assert.Contains("layer 1 'mlp.experts.0.gate_proj'", ex.Message);
        Assert.Contains($"layer {SyntheticEncoderGguf.Layers + 3} 'q_proj'", ex.Message);
        Assert.Contains("layer 2 'up_proj'", ex.Message);
        Assert.DoesNotContain("layer 0 'q_proj'", ex.Message);
        // an embedding forward refuses it too, before any compute
        Assert.Throws<LoraNotSupportedException>(() => Hidden((IEmbeddingModel)model, Docs[0], bad));
    }

    [Fact]
    public void BertHasNoGateSite_SoAGateEntryIsRefused()
    {
        var model = Load(SyntheticEncoderGguf.Bert);
        using var a = new LoraAdapter("gate", 1, 1f, ["gate_proj"]);
        a.AddLayerWeights(0, "gate_proj", Rank1(64, 128));
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, a));
        Assert.Contains("layer 0 'gate_proj'", ex.Message);
    }

    private static LoraLayerWeights Rank1(int inDim, int outDim) => new(LoraAdapter.AllocAligned(outDim), LoraAdapter.AllocAligned(inDim), inDim, outDim);

    // ─────────────────────────── adapter file mapping (PEFT + GGUF) ───────────────────────────

    private static float[] ViaHalf(float[] v) { for (int i = 0; i < v.Length; i++) v[i] = (float)(Half)v[i]; return v; }

    private static float[] Rand(Random r, int n, float s) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = (float)((r.NextDouble() * 2 - 1) * s); return v; }

    /// <summary>
    /// A BERT PEFT adapter with HF <c>BertModel</c> names: loaded, mapped onto q/k/v/o/up/down, applied, and compared with the oracle merged from the RAW tensors
    /// (independently of the loader): <c>W += (alpha / r) lora_B lora_A</c>.
    /// </summary>
    [Fact]
    public void PeftBertNames_MapToTheEncoderSites_AndMatchTheRawTensorOracle()
    {
        var d = SyntheticEncoderGguf.Bert;
        const int r = 6; const float alpha = 12f;
        var rng = new Random(5);
        var names = new (string Hf, string Site, int In, int Out)[]
        {
            ("attention.self.query", "attn_q", 64, 64), ("attention.self.key", "attn_k", 64, 64), ("attention.self.value", "attn_v", 64, 64),
            ("attention.output.dense", "attn_output", 64, 64), ("intermediate.dense", "ffn_up", 64, 128), ("output.dense", "ffn_down", 128, 64),
        };
        var raw = new Dictionary<(int L, string Site), (float[] A, float[] B, int In, int Out)>();
        var b = new SafetensorsFixtureBuilder();
        for (int l = 0; l < SyntheticEncoderGguf.Layers; l++)
            foreach (var (hf, site, inD, outD) in names)
            {
                var la = Rand(rng, r * inD, 0.2f); var lb = Rand(rng, outD * r, 0.2f);
                raw[(l, site)] = (la, lb, inD, outD);
                b.AddFloat32($"base_model.model.encoder.layer.{l}.{hf}.lora_A.weight", [r, inD], la);
                b.AddFloat32($"base_model.model.encoder.layer.{l}.{hf}.lora_B.weight", [outD, r], lb);
            }
        string dir = WritePeft(b, r, alpha, taskType: "FEATURE_EXTRACTION");
        Func<string, float[], float[]> oracle = (name, w) =>
        {
            var p = name.Split('.');
            if (p.Length != 4 || p[0] != "blk" || !raw.TryGetValue((int.Parse(p[1]), p[2]), out var t)) return w;
            return AddRawDelta(w, t.A, t.B, t.In, t.Out, r, alpha / r, 0);
        };
        var gguf = Load(d);
        var config = gguf.Config;
        using var adapter = PeftAdapterLoader.LoadFromDirectory("peft-bert", dir, config);
        Assert.Equal(SyntheticEncoderGguf.Layers * 6, ((LoraAdapter)adapter).LayerWeights.Count);
        Assert.NotNull(adapter.GetLayerWeights(3, "down_proj"));
        var merged = (IEmbeddingModel)Load(d, oracle);
        foreach (var doc in Docs)
        {
            double err = RelL2(Hidden((IEmbeddingModel)gguf, doc, adapter), Hidden(merged, doc, null));
            _out.WriteLine($"peft bert relL2 {err:E2}");
            Assert.True(err < 5e-6, $"relL2 {err:E2}");
        }
    }

    /// <summary>nomic-bert: the fused <c>attn.Wqkv</c> PEFT adapter is split into q / k / v (own copy of the shared down-projection, a third of the up-projection rows each) and fc11 / fc12 / fc2 / out_proj map to up / gate / down / o.</summary>
    [Fact]
    public void PeftNomicNames_SplitTheFusedQkv_AndMatchTheRawTensorOracle()
    {
        var d = SyntheticEncoderGguf.NomicBert;
        const int r = 5; const float alpha = 7f;
        var rng = new Random(9);
        var names = new (string Hf, string Site, int In, int Out)[]
        {
            ("attn.Wqkv", "attn_qkv", 64, 192), ("attn.out_proj", "attn_output", 64, 64),
            ("mlp.fc11", "ffn_up", 64, 128), ("mlp.fc12", "ffn_gate", 64, 128), ("mlp.fc2", "ffn_down", 128, 64),
        };
        var raw = new Dictionary<(int L, string Site), (float[] A, float[] B, int In, int Out)>();
        var b = new SafetensorsFixtureBuilder();
        for (int l = 0; l < SyntheticEncoderGguf.Layers; l++)
            foreach (var (hf, site, inD, outD) in names)
            {
                var la = Rand(rng, r * inD, 0.2f); var lb = Rand(rng, outD * r, 0.2f);
                raw[(l, site)] = (la, lb, inD, outD);
                b.AddFloat32($"base_model.model.encoder.layers.{l}.{hf}.lora_A.weight", [r, inD], la);
                b.AddFloat32($"base_model.model.encoder.layers.{l}.{hf}.lora_B.weight", [outD, r], lb);
            }
        string dir = WritePeft(b, r, alpha, taskType: null);
        Func<string, float[], float[]> oracle = (name, w) =>
        {
            var p = name.Split('.');
            if (p.Length != 4 || p[0] != "blk" || !raw.TryGetValue((int.Parse(p[1]), p[2]), out var t)) return w;
            return AddRawDelta(w, t.A, t.B, t.In, t.Out, r, alpha / r, 0);   // Wqkv: ONE delta over all 3h rows, exactly as HF computes it
        };
        var model = Load(d);
        using var adapter = PeftAdapterLoader.LoadFromDirectory("peft-nomic", dir, model.Config);
        var conc = (LoraAdapter)adapter;
        Assert.Equal(SyntheticEncoderGguf.Layers * 7, conc.LayerWeights.Count);   // q k v o up gate down
        Assert.NotNull(adapter.GetLayerWeights(0, "v_proj"));
        Assert.Null(adapter.GetLayerWeights(0, "Wqkv"));
        var merged = (IEmbeddingModel)Load(d, oracle);
        foreach (var doc in Docs)
        {
            double err = RelL2(Hidden((IEmbeddingModel)model, doc, adapter), Hidden(merged, doc, null));
            _out.WriteLine($"peft nomic relL2 {err:E2}");
            Assert.True(err < 5e-6, $"relL2 {err:E2}");
        }
    }

    /// <summary>The llama.cpp adapter GGUF route: <c>attn_qkv</c> on a nomic-bert base splits into q/k/v (it is the Gated-DeltaNet <c>in_proj_qkv</c> on a Qwen3.5 base); the rest map as on decoders.</summary>
    [Fact]
    public void GgufAdapter_NomicFusedQkvSplits_AndMatchesTheRawTensorOracle()
    {
        var d = SyntheticEncoderGguf.NomicBert;
        const int r = 4; const float alpha = 6f;
        var rng = new Random(13);
        var sites = new (string Site, int In, int Out)[] { ("attn_qkv", 64, 192), ("attn_output", 64, 64), ("ffn_up", 64, 128), ("ffn_gate", 64, 128), ("ffn_down", 128, 64) };
        var raw = new Dictionary<(int L, string Site), (float[] A, float[] B, int In, int Out)>();
        var w = new GgufWriter();
        w.AddString("general.architecture", "nomic-bert");
        w.AddString("general.type", "adapter");
        w.AddString("adapter.type", "lora");
        w.AddFloat32("adapter.lora.alpha", alpha);
        for (int l = 0; l < SyntheticEncoderGguf.Layers; l++)
            foreach (var (site, inD, outD) in sites)
            {
                var la = ViaHalf(Rand(rng, r * inD, 0.2f)); var lb = ViaHalf(Rand(rng, outD * r, 0.2f));   // the loader narrows F32 factors to F16 (precision rule 1)
                raw[(l, site)] = (la, lb, inD, outD);
                w.AddTensor($"blk.{l}.{site}.weight.lora_a", [inD, r], (uint)QuantizationType.F32, MemoryMarshal.AsBytes(la.AsSpan()).ToArray());
                w.AddTensor($"blk.{l}.{site}.weight.lora_b", [r, outD], (uint)QuantizationType.F32, MemoryMarshal.AsBytes(lb.AsSpan()).ToArray());
            }
        string path = Path.Combine(_dir, "nomic-adapter.gguf");
        File.WriteAllBytes(path, w.Build());
        Func<string, float[], float[]> oracle = (name, wt) =>
        {
            var p = name.Split('.');
            if (p.Length != 4 || p[0] != "blk" || !raw.TryGetValue((int.Parse(p[1]), p[2]), out var t)) return wt;
            return AddRawDelta(wt, t.A, t.B, t.In, t.Out, r, alpha / r, 0);
        };
        var model = Load(d);
        using var adapter = GgufLoraAdapterLoader.LoadAny("gguf-nomic", path, model.Config);
        Assert.NotNull(adapter.GetLayerWeights(2, "q_proj"));
        Assert.Null(adapter.GetLayerWeights(2, "in_proj_qkv"));
        var merged = (IEmbeddingModel)Load(d, oracle);
        foreach (var doc in Docs)
        {
            double err = RelL2(Hidden((IEmbeddingModel)model, doc, adapter), Hidden(merged, doc, null));
            _out.WriteLine($"gguf nomic relL2 {err:E2}");
            Assert.True(err < 5e-6, $"relL2 {err:E2}");
        }
    }

    private string WritePeft(SafetensorsFixtureBuilder b, int rank, float alpha, string? taskType)
    {
        string dir = Path.Combine(_dir, "peft-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new Dictionary<string, object?>
        {
            ["r"] = rank, ["lora_alpha"] = alpha, ["target_modules"] = new[] { "query" }, ["lora_dropout"] = 0.0, ["bias"] = "none",
            ["task_type"] = taskType, ["use_rslora"] = false, ["use_dora"] = false,
        }));
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    /// <summary>W[o, i] += scale * sum_k lora_B[o, k] * lora_A[k, i] (PEFT layout), double accumulation.</summary>
    private static float[] AddRawDelta(float[] w, float[] loraA, float[] loraB, int inD, int outD, int r, float scale, int rowOffset)
    {
        var m = (float[])w.Clone();
        for (int o = 0; o < outD; o++)
            for (int i = 0; i < inD; i++)
            {
                double acc = 0;
                for (int k = 0; k < r; k++) acc += (double)loraB[o * r + k] * loraA[k * inD + i];
                m[(long)(rowOffset + o) * inD + i] += (float)(scale * acc);
            }
        return m;
    }
}

internal static class EmbeddingModelTestExtensions
{
    /// <summary>Hidden size of an encoder / embedder under test.</summary>
    public static int GetHiddenSize(this IEmbeddingModel m) => ((IModel)m).Config.HiddenSize;
}
