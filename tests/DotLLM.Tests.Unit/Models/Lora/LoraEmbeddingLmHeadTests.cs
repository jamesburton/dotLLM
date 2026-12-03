using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Embedding (<c>lora_embedding_A/B</c>) and LM-head LoRA (#2173). Two independent oracles:
/// (1) the REAL <c>peft</c> (<c>scripts/lora/peft_embedding_lmhead_oracle.py</c>): what a real <c>Embedding</c> / <c>Linear</c> LoRA adds in a forward, including a Gemma-style
/// <c>embed_scale</c> and a tied model where only one side is adapted (peft wraps modules, so nothing crosses over); (2) merged-weights models run on the CPU dense host: the
/// embedding table and the head weight rebuilt as <c>W + scale * delta</c>, tied models rebuilt with DIFFERENT tables (peft semantics), the Gemma scale included.
/// </summary>
public sealed unsafe class LoraEmbeddingLmHeadTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-lora-emb-{Guid.NewGuid():N}");
    public LoraEmbeddingLmHeadTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    // ── real-peft oracle ─────────────────────────────────────────────────────────────────────────────────────────────

    private static string RepoRoot()
    {
        string? d = AppContext.BaseDirectory;
        while (d is not null && !Directory.Exists(Path.Combine(d, "scripts", "lora"))) d = Path.GetDirectoryName(d);
        return d ?? throw new InvalidOperationException("repo root not found");
    }

    private static JsonDocument Oracle() => JsonDocument.Parse(File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "lora", "fixtures", "peft_embedding_lmhead_oracle.json")));

    public static IEnumerable<object[]> CaseNames() { using var d = Oracle(); foreach (var c in d.RootElement.GetProperty("cases").EnumerateObject()) yield return [c.Name]; }

    private string WritePeft(JsonElement c, Action<SafetensorsFixtureBuilder>? extra = null, string? config = null)
    {
        string dir = Path.Combine(_scratch, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), config ?? c.GetProperty("config").GetRawText());
        var b = new SafetensorsFixtureBuilder();
        foreach (var t in c.GetProperty("tensors").EnumerateObject())
            b.AddFloat32(t.Name, t.Value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray(), t.Value.GetProperty("data").EnumerateArray().Select(e => (float)e.GetDouble()).ToArray());
        extra?.Invoke(b);
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(x => x.GetDouble()).ToArray();

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void LoadedSites_MatchPeftsForwardDelta(string caseName)
    {
        using var doc = Oracle();
        var root = doc.RootElement; var c = root.GetProperty("cases").GetProperty(caseName);
        int vocab = root.GetProperty("vocab").GetInt32(), hidden = root.GetProperty("hidden").GetInt32();
        using var adapter = PeftAdapterLoader.LoadFromDirectory(caseName, WritePeft(c));
        float scale = adapter.Alpha / adapter.Rank; int r = adapter.Rank;
        var spec = c.GetProperty("spec");
        var targets = spec.GetProperty("targets").EnumerateArray().Select(x => x.GetString()).ToArray();
        double embedScale = spec.GetProperty("scale").GetDouble();

        var emb = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite);
        var head = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite);
        Assert.Equal(targets.Contains("embed_tokens"), emb is not null);   // the embedding tensors are no longer silently dropped
        Assert.Equal(targets.Contains("lm_head"), head is not null);       // and a tied model's untargeted side gets no site

        if (emb is { } e)
        {
            Assert.Equal((vocab, hidden), (e.InputDim, e.OutputDim));
            double[] expected = Doubles(c.GetProperty("embed_delta_rows"));
            int[] tokens = c.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            double worst = 0, peak = expected.Max(Math.Abs);
            float* A = (float*)e.AHandle, B = (float*)e.BHandle;
            for (int t = 0; t < tokens.Length; t++)
                for (int o = 0; o < hidden; o++)
                {
                    double acc = 0;
                    for (int k = 0; k < r; k++) acc += (double)A[o * r + k] * B[(long)k * vocab + tokens[t]];
                    worst = Math.Max(worst, Math.Abs(acc * scale * embedScale - expected[t * hidden + o]));
                }
            Assert.True(peak > 0.1, "fixture: the embedding delta must be non-trivial");
            Assert.True(worst <= 2e-6 * peak, $"{caseName}: embedding delta differs from peft by {worst:E2} (peak {peak:E2})");
        }
        double[] headExpected = Doubles(c.GetProperty("head_delta_rows")), hin = Doubles(c.GetProperty("head_in"));
        if (head is { } h)
        {
            Assert.Equal((hidden, vocab), (h.InputDim, h.OutputDim));
            float* A = (float*)h.AHandle, B = (float*)h.BHandle;
            double worst = 0, peak = headExpected.Max(Math.Abs);
            for (int row = 0; row < hin.Length / hidden; row++)
                for (int v = 0; v < vocab; v++)
                {
                    double acc = 0;
                    for (int k = 0; k < r; k++)
                    {
                        double tmp = 0;
                        for (int i = 0; i < hidden; i++) tmp += B[k * hidden + i] * hin[row * hidden + i];
                        acc += A[v * r + k] * tmp;
                    }
                    worst = Math.Max(worst, Math.Abs(acc * scale - headExpected[row * vocab + v]));
                }
            Assert.True(worst <= 2e-5 * peak, $"{caseName}: head delta differs from peft by {worst:E2} (peak {peak:E2})");
        }
        else
        {
            // peft's own answer for the side that was NOT adapted on a tied model: the head did not move (an adapter on one side never applies to the other).
            Assert.True(headExpected.All(x => x == 0.0), "peft: an embedding-only adapter on a tied model must leave the head untouched");
        }
    }

    [Fact]
    public void FullReplacementWeights_AreRefusedByName()
    {
        using var doc = Oracle();
        var c = doc.RootElement.GetProperty("cases").GetProperty("both_plain");
        // (a) config declares modules_to_save
        var cfg = JsonSerializer.Deserialize<Dictionary<string, JsonElement>>(c.GetProperty("config").GetRawText())!.ToDictionary(kv => kv.Key, kv => (object)kv.Value);
        cfg["modules_to_save"] = new[] { "lm_head" };
        var ex1 = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("m", WritePeft(c, config: JsonSerializer.Serialize(cfg))));
        Assert.Contains("full replacement", ex1.Message, StringComparison.Ordinal);
        Assert.Contains("modules_to_save", ex1.Message, StringComparison.Ordinal);
        // (b) a plain replacement tensor in the file (what peft writes under modules_to_save, and the table it saves next to an embedding LoRA when the vocab grew)
        foreach (string name in new[] { "base_model.model.lm_head.weight", "base_model.model.model.embed_tokens.weight", "base_model.model.model.embed_tokens.base_layer.weight",
                                        "base_model.model.lm_head.modules_to_save.default.weight" })
        {
            var ex = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("m", WritePeft(c, b => b.AddFloat32(name, [11, 6]))));
            Assert.Contains(name, ex.Message, StringComparison.Ordinal);
            Assert.Contains("not LoRA", ex.Message, StringComparison.Ordinal);
        }
    }

    // ── merged-weights oracle on the CPU dense host ──────────────────────────────────────────────────────────────────

    private const int Hidden = 32, Heads = 2, HeadDim = 16, Inter = 48, Vocab = 24, Layers = 2, Rank = 3;
    private const float Alpha = 4.5f;   // scale 1.5

    private static float[] Rnd(Random rng, int n, float s) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * s)).ToArray();

    private ModelConfig Config(float embedScale) => new()
    {
        Architecture = Architecture.Llama, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads,
        HeadDim = HeadDim, MaxSequenceLength = 64, NormEpsilon = 1e-5f, EmbeddingScale = embedScale == 1f ? null : embedScale,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.Norm),
    };

    /// <summary>A model whose embedding table is <c>emb + embDelta</c> and whose head is <c>head + headDelta</c> (the head tensor is omitted when <paramref name="tied"/>, so the head aliases the table).</summary>
    private (TransformerModel Model, IDisposable File) Build(float embedScale, bool tied, float[]? embDelta, float[]? headDelta, bool crossApply = false)
    {
        var rng = new Random(42);
        var b = new SafetensorsFixtureBuilder();
        float[] emb = Rnd(rng, Vocab * Hidden, 0.2f);
        float[] embUsed = (float[])emb.Clone();
        if (embDelta is not null) for (int i = 0; i < embUsed.Length; i++) embUsed[i] += embDelta[i];
        b.AddFloat32("model.embed_tokens.weight", [Vocab, Hidden], embUsed);
        b.AddFloat32("model.norm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
        for (int l = 0; l < Layers; l++)
        {
            b.AddFloat32($"model.layers.{l}.input_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            b.AddFloat32($"model.layers.{l}.post_attention_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            foreach (var (n, o, i) in new[] { ("self_attn.q_proj", Heads * HeadDim, Hidden), ("self_attn.k_proj", Heads * HeadDim, Hidden), ("self_attn.v_proj", Heads * HeadDim, Hidden),
                                              ("self_attn.o_proj", Hidden, Heads * HeadDim), ("mlp.gate_proj", Inter, Hidden), ("mlp.up_proj", Inter, Hidden), ("mlp.down_proj", Hidden, Inter) })
                b.AddFloat32($"model.layers.{l}.{n}.weight", [o, i], Rnd(rng, o * i, 0.15f));
        }
        if (!tied)
        {
            float[] head = Rnd(rng, Vocab * Hidden, 0.2f);
            if (headDelta is not null) for (int i = 0; i < head.Length; i++) head[i] += headDelta[i];
            b.AddFloat32("lm_head.weight", [Vocab, Hidden], head);
        }
        else if ((embDelta is not null && !crossApply) || headDelta is not null)
        {
            // Tied model, oracle for an adapter on ONE side: the lookup table and the head are different tensors (peft wraps modules; nothing crosses over). The head is the BASE table
            // (plus the head delta when there is one). With crossApply the head is left to alias the moved table: the wrong, merged-into-the-tied-table answer.
            float[] head = (float[])emb.Clone();
            if (headDelta is not null) for (int i = 0; i < head.Length; i++) head[i] += headDelta[i];
            b.AddFloat32("lm_head.weight", [Vocab, Hidden], head);
        }
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        b.WriteTo(path);
        var file = SafetensorsFile.Open(path);
        return (TransformerModel.LoadFromSafetensors(file, Config(embedScale)), file);
    }

    /// <summary>The embedding and head adapters with random factors, and the dense deltas they merge to (computed independently, in double).</summary>
    private static (LoraAdapter Adapter, float[] EmbDelta, float[] HeadDelta) BuildAdapter(bool embed, bool head)
    {
        var rng = new Random(9);
        var targets = new List<string>(); if (embed) targets.Add("embed_tokens"); if (head) targets.Add("lm_head");
        var adapter = new LoraAdapter("eh", Rank, Alpha, targets);
        float scale = Alpha / Rank;
        float[] dE = new float[Vocab * Hidden], dH = new float[Vocab * Hidden];
        void Add(string site, int inDim, int outDim, float[] delta, bool embedding)
        {
            float[] bDown = Rnd(rng, Rank * inDim, 0.4f), aUp = Rnd(rng, outDim * Rank, 0.4f);
            nint bH = LoraAdapter.AllocAligned(bDown.Length), aH = LoraAdapter.AllocAligned(aUp.Length);
            bDown.CopyTo(new Span<float>((void*)bH, bDown.Length)); aUp.CopyTo(new Span<float>((void*)aH, aUp.Length));
            adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(aH, bH, inDim, outDim));
            for (int o = 0; o < outDim; o++)
                for (int i = 0; i < inDim; i++)
                {
                    double acc = 0;
                    for (int k = 0; k < Rank; k++) acc += (double)aUp[o * Rank + k] * bDown[k * inDim + i];
                    // embedding: delta table [vocab, hidden] = (A_up[hidden, r] B[r, vocab])^T; head weight [vocab, hidden] = A_up[vocab, r] B[r, hidden]
                    if (embedding) delta[i * Hidden + o] = (float)(acc * scale); else delta[o * Hidden + i] = (float)(acc * scale);
                }
        }
        if (embed) Add("embed_tokens", Vocab, Hidden, dE, embedding: true);
        if (head) Add("lm_head", Hidden, Vocab, dH, embedding: false);
        return (adapter, dE, dH);
    }

    private static float[] Logits(TransformerModel m, ILoraAdapter? adapter, int[] tokens)
    {
        using var t = m.Forward(tokens, Enumerable.Range(0, tokens.Length).ToArray(), deviceId: -1, kvCache: null, adapter: adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();
    }

    private static float Worst(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private void AssertMatchesMerged(float embedScale, bool tied, bool embed, bool head)
    {
        var (adapter, dE, dH) = BuildAdapter(embed, head);
        using var _ = adapter;
        int[] tokens = [1, 5, 9, 5, 3, 22];
        var runtime = Build(embedScale, tied, null, null);
        var merged = Build(embedScale, tied, embed ? dE : null, head ? dH : null);
        try
        {
            float[] expected = Logits(merged.Model, null, tokens), actual = Logits(runtime.Model, adapter, tokens), baseline = Logits(runtime.Model, null, tokens);
            float moved = Worst(expected, baseline);
            Assert.True(moved > 5e-2f, $"fixture too weak: the adapter moves the logits by only {moved:E2}");
            float err = Worst(expected, actual);
            Assert.True(err <= 2e-4f * Math.Max(1f, expected.Max(MathF.Abs)), $"embed={embed} head={head} tied={tied} scale={embedScale}: runtime vs merged {err:E3} (effect {moved:E3})");
        }
        finally { runtime.Model.Dispose(); runtime.File.Dispose(); merged.Model.Dispose(); merged.File.Dispose(); }
    }

    [Fact] public void EmbeddingAndHead_Untied_MatchMergedWeights() => AssertMatchesMerged(1f, tied: false, embed: true, head: true);
    [Fact] public void EmbeddingOnly_Untied_MatchesMergedWeights() => AssertMatchesMerged(1f, tied: false, embed: true, head: false);
    [Fact] public void HeadOnly_Untied_MatchesMergedWeights() => AssertMatchesMerged(1f, tied: false, embed: false, head: true);

    /// <summary>Gemma scales the embedding by sqrt(hidden): the delta is added BEFORE that multiply (peft multiplies the adapter output by embed_scale too).</summary>
    [Fact] public void EmbeddingOnly_WithAGemmaEmbeddingScale_AddsTheDeltaBeforeTheScale() => AssertMatchesMerged(2.5f, tied: false, embed: true, head: true);

    /// <summary>
    /// Tied embeddings, embedding-only adapter: only the LOOKUP changes; the head keeps the BASE table (peft wraps modules, an adapter on one side never reaches the other; the real-peft
    /// case <c>embed_only_tied</c> shows the head delta is exactly 0). The cross-applied alternative (the delta merged into the shared table, so the head moves too) must differ
    /// measurably, or this test could not fail.
    /// </summary>
    [Fact]
    public void TiedModel_EmbeddingAdapter_DoesNotReachTheHead()
    {
        AssertMatchesMerged(1f, tied: true, embed: true, head: false);
        var (adapter, dE, _) = BuildAdapter(embed: true, head: false);
        using var _a = adapter;
        int[] tokens = [1, 5, 9, 5, 3, 22];
        var tied = Build(1f, tied: true, null, null);
        var crossed = Build(1f, tied: true, dE, null, crossApply: true);
        try
        {
            float apart = Worst(Logits(crossed.Model, null, tokens), Logits(tied.Model, adapter, tokens));
            Assert.True(apart > 5e-2f, $"fixture: the cross-applied oracle must be distinguishable from the runtime ({apart:E2})");
        }
        finally { tied.Model.Dispose(); tied.File.Dispose(); crossed.Model.Dispose(); crossed.File.Dispose(); }
    }

    /// <summary>Tied embeddings, head-only adapter: the head moves, the lookup keeps the base table (the oracle model has a separate head = base + delta).</summary>
    [Fact]
    public void TiedModel_HeadAdapter_DoesNotReachTheLookup() => AssertMatchesMerged(1f, tied: true, embed: false, head: true);

    /// <summary>Tied model with BOTH sites adapted: each side gets its own delta, neither the other's.</summary>
    [Fact]
    public void TiedModel_BothSites_EachSideGetsItsOwnDelta()
    {
        var (adapter, dE, dH) = BuildAdapter(embed: true, head: true);
        using var _a = adapter;
        int[] tokens = [1, 5, 9, 5, 3, 22];
        var tied = Build(1f, tied: true, null, null);
        // lookup = base + dE, head = base + dH: the tied builder takes one table, so build the oracle by moving the head tensor explicitly.
        var rng = new Random(42);
        var oracle = Build(1f, tied: true, dE, dH);   // head = base table + dH, lookup = base + dE
        try
        {
            float err = Worst(Logits(oracle.Model, null, tokens), Logits(tied.Model, adapter, tokens));
            Assert.True(err < 2e-4f * 8, $"both sites on a tied model: {err:E2}");
        }
        finally { tied.Model.Dispose(); tied.File.Dispose(); oracle.Model.Dispose(); oracle.File.Dispose(); }
    }

    [Fact]
    public void ForwardBatch_AppliesEachRequestsOwnHeadAndEmbeddingAdapter()
    {
        var (adapter, dE, dH) = BuildAdapter(embed: true, head: true);
        using var _a = adapter;
        int[] tA = [1, 5, 9, 3], tB = [2, 4, 6, 8, 10];
        var runtime = Build(1f, false, null, null);
        var merged = Build(1f, false, dE, dH);
        try
        {
            var cfg = runtime.Model.Config;
            SimpleKvCache Kv() => new(cfg.NumLayers, cfg.NumKvHeads, cfg.HeadDim, 64);
            using var k0 = Kv(); using var k1 = Kv();
            var batch = runtime.Model.ForwardBatch([
                new() { TokenIds = tA, Positions = Enumerable.Range(0, tA.Length).ToArray(), KvCache = k0, Adapter = adapter },
                new() { TokenIds = tB, Positions = Enumerable.Range(0, tB.Length).ToArray(), KvCache = k1 }], -1);
            float[] Flat(DotLLM.Core.Tensors.ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();
            float errA = Worst(Logits(merged.Model, null, tA), Flat(batch[0]));
            float errB = Worst(Logits(runtime.Model, null, tB), Flat(batch[1]));
            Assert.True(errA < 1e-3f, $"adapter request vs merged: {errA:E2}");
            Assert.True(errB < 1e-3f, $"adapter-less request must stay the base model: {errB:E2}");
            foreach (var t in batch) t.Dispose();
        }
        finally { runtime.Model.Dispose(); runtime.File.Dispose(); merged.Model.Dispose(); merged.File.Dispose(); }
    }

    /// <summary>A host with no embedding / head hook refuses the adapter by name, before any compute (never a silent drop): the CPU Qwen3.5 / 3.6 MoE hybrid stands for the hosts that are not wired yet.</summary>
    [Theory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void AHostWithoutAHook_RefusesTheModelLevelSiteByName(string site)
    {
        using var fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture.Build(5);
        const int hidden = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture.Hidden, vocab = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture.VocabSize;
        int inDim = site == "embed_tokens" ? vocab : hidden, outDim = site == "embed_tokens" ? hidden : vocab;
        using var adapter = new LoraAdapter("m", 2, 4f, [site]);
        adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * 2), LoraAdapter.AllocAligned(2 * inDim), inDim, outDim));
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, vocab, hidden);
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.Forward([1, 2], [0, 1], -1, null, adapter));
        Assert.Contains(site, ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ModelLevelSites_AreCheckedAgainstTheModelShape()
    {
        var cfg = Config(1f);
        var (good, _, _) = BuildAdapter(embed: true, head: true);
        using var _g = good;
        Assert.True(good.IsCompatible(cfg));
        var bad = new LoraAdapter("bad", Rank, Alpha, ["lm_head"]);
        nint b = LoraAdapter.AllocAligned(Rank * Hidden), a = LoraAdapter.AllocAligned(Hidden * Rank);   // head with the dims swapped (vocab != hidden)
        bad.AddLayerWeights(LoraAdapter.ModelLayerIndex, "lm_head", new LoraLayerWeights(a, b, Vocab, Hidden));
        using var _b = bad;
        Assert.False(bad.IsCompatible(cfg));
    }
}
