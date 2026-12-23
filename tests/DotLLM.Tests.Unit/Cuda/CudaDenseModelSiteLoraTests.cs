using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Lora;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// End-to-end embedding / LM-head LoRA on the dense CUDA host (<see cref="CudaTransformerModel"/>, cached F16 forward; #2332). Oracle: the SAME CUDA host run on a merged-weights model
/// (the embedding table and the head weight rebuilt as <c>W + scale * delta</c>, computed in double from the factors, per-site rank and scale; tied models rebuilt with DIFFERENT tables,
/// peft semantics). vocab 300, hidden 32, embedding rank 5, head rank 3 (all different), per-site scales 1.5 / 0.75 (a third value is the adapter-level scale). Mutants flip one behaviour of
/// <see cref="CudaModelSiteLora"/> each and must move the logits away from the merged oracle.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaDenseModelSiteLoraTests : IDisposable
{
    private const int Vocab = 300, Hidden = 32, Heads = 2, HeadDim = 16, Inter = 48, Layers = 2;
    private static readonly int[] Tokens = [1, 5, 129, 5, 3, 299, 42, 128];

    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-msl-{Guid.NewGuid():N}");
    private readonly List<SafetensorsFile> _files = [];

    public CudaDenseModelSiteLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose()
    {
        foreach (var f in _files) f.Dispose();
        try { Directory.Delete(_scratch, true); } catch { /* best-effort */ }
    }

    private static bool Cuda()
    {
        string lib = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaDevice.IsAvailable();
    }

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lora_embed_gather.ptx"))) return full;
        }
        return null;
    }

    private static ModelConfig Config(bool tied) => new()
    {
        Architecture = Architecture.Llama, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads,
        HeadDim = HeadDim, MaxSequenceLength = 64, NormEpsilon = 1e-5f, TiedEmbeddings = tied,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.Norm),
    };

    private static float[] Rnd(Random rng, int n, float s) => ModelSiteLoraFixture.Rnd(rng, n, s);

    /// <summary>A model whose table is <c>emb + embDelta</c> and whose head is <c>head + headDelta</c> (a tied model has no head tensor unless a side was moved: peft wraps modules, nothing crosses over).</summary>
    private CudaTransformerModel Build(bool tied, float[]? embDelta, float[]? headDelta, bool crossApply = false, Func<ModelConfig, ModelConfig>? configure = null, Func<float[], float[]>? embFn = null, Func<float[], float[]>? headFn = null)
    {
        var rng = new Random(42);
        var b = new SafetensorsFixtureBuilder();
        float[] emb = Rnd(rng, Vocab * Hidden, 0.2f), used = (float[])emb.Clone();
        if (embDelta is not null) for (int i = 0; i < used.Length; i++) used[i] += embDelta[i];
        if (embFn is not null) used = embFn(emb);   // DoRA oracle: the table rebuilt as g (.) (W + dW)
        b.AddFloat32("model.embed_tokens.weight", [Vocab, Hidden], used);
        b.AddFloat32("model.norm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
        for (int l = 0; l < Layers; l++)
        {
            b.AddFloat32($"model.layers.{l}.input_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            b.AddFloat32($"model.layers.{l}.post_attention_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            foreach (var (n, o, i) in new[] { ("self_attn.q_proj", Heads * HeadDim, Hidden), ("self_attn.k_proj", Heads * HeadDim, Hidden), ("self_attn.v_proj", Heads * HeadDim, Hidden),
                                              ("self_attn.o_proj", Hidden, Heads * HeadDim), ("mlp.gate_proj", Inter, Hidden), ("mlp.up_proj", Inter, Hidden), ("mlp.down_proj", Hidden, Inter) })
                b.AddFloat32($"model.layers.{l}.{n}.weight", [o, i], Rnd(rng, o * i, 0.15f));
        }
        bool splitHead = !tied || headDelta is not null || (embDelta is not null && !crossApply);
        if (!tied)
        {
            float[] head = Rnd(rng, Vocab * Hidden, 0.2f);
            if (headDelta is not null) for (int i = 0; i < head.Length; i++) head[i] += headDelta[i];
            if (headFn is not null) head = headFn(head);
            b.AddFloat32("lm_head.weight", [Vocab, Hidden], head);
        }
        else if (splitHead)
        {
            float[] head = (float[])emb.Clone();
            if (headDelta is not null) for (int i = 0; i < head.Length; i++) head[i] += headDelta[i];
            b.AddFloat32("lm_head.weight", [Vocab, Hidden], head);
        }
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        b.WriteTo(path);
        var file = SafetensorsFile.Open(path);
        _files.Add(file);
        var cfg = Config(tied && !splitHead);
        return CudaTransformerModel.LoadFromSafetensors(file, configure is null ? cfg : configure(cfg), 0, Ptx());
    }

    /// <summary>The embedding / head adapter (per-site rank 5 / 3, scale 1.5 / 0.75) and the dense deltas it merges to, in double.</summary>
    private static (LoraAdapter Adapter, float[] EmbDelta, float[] HeadDelta) BuildAdapter(bool embed, bool head, float embScale = 1.5f, float headScale = 0.75f)
    {
        var adapter = ModelSiteLoraFixture.Build("eh", Vocab, Hidden, embed, head, embScale: embScale, headScale: headScale, seed: 9);
        float[] dE = new float[Vocab * Hidden], dH = new float[Vocab * Hidden];
        if (embed)
        {
            var w = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite)!.Value;
            ILoraAdapter ia = adapter; int r = ia.RankFor(in w); float s = ia.ScaleFor(in w);
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;   // A [hidden, r], B [r, vocab]
            for (int v = 0; v < Vocab; v++)
                for (int o = 0; o < Hidden; o++)
                {
                    double acc = 0; for (int k = 0; k < r; k++) acc += (double)A[o * r + k] * B[k * Vocab + v];
                    dE[v * Hidden + o] = (float)(acc * s);
                }
        }
        if (head)
        {
            var w = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite)!.Value;
            ILoraAdapter ia = adapter; int r = ia.RankFor(in w); float s = ia.ScaleFor(in w);
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;   // A [vocab, r], B [r, hidden]
            for (int v = 0; v < Vocab; v++)
                for (int i = 0; i < Hidden; i++)
                {
                    double acc = 0; for (int k = 0; k < r; k++) acc += (double)A[v * r + k] * B[k * Hidden + i];
                    dH[v * Hidden + i] = (float)(acc * s);
                }
        }
        return (adapter, dE, dH);
    }

    private static float[] Logits(CudaTransformerModel m, ILoraAdapter? adapter, int[]? tokens = null)
    {
        tokens ??= Tokens;
        using var kv = m.CreateKvCache(64);
        using ITensor t = m.Forward(tokens, Enumerable.Range(0, tokens.Length).ToArray(), 0, kv, adapter);
        var f = new float[Vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * Vocab, Vocab).CopyTo(f);
        return f;
    }

    private static float Worst(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private static bool SameBits(float[] a, float[] b) { for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) return false; return true; }

    private bool Gate(out string ptx)
    {
        ptx = Ptx() ?? "";
        return Cuda() && ptx.Length > 0;
    }

    private void AssertMatchesMerged(bool tied, bool embed, bool head, string tag)
    {
        var (adapter, dE, dH) = BuildAdapter(embed, head);
        using var _ = adapter;
        using var runtime = Build(tied, null, null);
        using var merged = Build(tied, embed ? dE : null, head ? dH : null);
        float[] expected = Logits(merged, null), actual = Logits(runtime, adapter), baseline = Logits(runtime, null);
        float moved = Worst(expected, baseline), err = Worst(expected, actual);
        _out.WriteLine($"{tag}: effect {moved:E3}, runtime-vs-merged {err:E3}");
        Assert.True(moved > 5e-2f, $"fixture too weak: the adapter moves the logits by only {moved:E2}");
        Assert.True(err <= 0.05f * moved, $"{tag}: runtime vs merged {err:E3} (effect {moved:E3})");
    }

    [SkippableFact] public void EmbeddingAndHead_Untied_MatchMergedWeights() { Skip.IfNot(Gate(out _), "No CUDA GPU / PTX"); AssertMatchesMerged(false, true, true, "both untied"); }
    [SkippableFact] public void EmbeddingOnly_Untied_MatchesMergedWeights() { Skip.IfNot(Gate(out _), "No CUDA GPU / PTX"); AssertMatchesMerged(false, true, false, "embedding only (a model-sites-only adapter)"); }
    [SkippableFact] public void HeadOnly_Untied_MatchesMergedWeights() { Skip.IfNot(Gate(out _), "No CUDA GPU / PTX"); AssertMatchesMerged(false, false, true, "head only (a model-sites-only adapter)"); }
    [SkippableFact] public void TiedModel_EmbeddingAdapter_DoesNotReachTheHead() { Skip.IfNot(Gate(out _), "No CUDA GPU / PTX"); AssertMatchesMerged(true, true, false, "tied, embedding only"); }
    [SkippableFact] public void TiedModel_HeadAdapter_DoesNotReachTheLookup() { Skip.IfNot(Gate(out _), "No CUDA GPU / PTX"); AssertMatchesMerged(true, false, true, "tied, head only"); }

    /// <summary>The cross-applied alternative (the embedding delta merged into the shared table, so the head moves too) must be distinguishable, or the tied tests above could not fail.</summary>
    [SkippableFact]
    public void TiedModel_CrossAppliedOracle_IsDistinguishable()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (adapter, dE, _) = BuildAdapter(true, false);
        using var _a = adapter;
        using var tied = Build(true, null, null);
        using var crossed = Build(true, dE, null, crossApply: true);
        float apart = Worst(Logits(crossed, null), Logits(tied, adapter));
        _out.WriteLine($"cross-applied vs runtime: {apart:E3}");
        Assert.True(apart > 5e-2f, $"the cross-applied oracle must differ from the runtime ({apart:E2})");
    }

    /// <summary>
    /// A captured decode graph has no model-site hook (the embedding gather and the head delta are not in it), so a replay under a model-sites-only adapter would silently drop both sites on every decoded
    /// token. With <see cref="CudaTransformerModel.UseGraphCapture"/> on: the control (no adapter) must replay a graph, the adapter run must NOT replay or capture one (it runs eagerly) and must still match the
    /// merged-weights model decode step by decode step; the next no-adapter decode goes back to the graph.
    /// </summary>
    [SkippableFact]
    public void DecodeGraph_IsNotReplayed_WhileAModelSiteAdapterIsActive()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (adapter, dE, dH) = BuildAdapter(true, true);
        using var _a = adapter;
        using var runtime = Build(false, null, null);
        using var merged = Build(false, dE, dH);
        runtime.UseGraphCapture = true;
        merged.UseGraphCapture = true;
        int[] prompt = Tokens[..5];
        int[] decode = [7, 40, 3, 250];

        List<float[]> Steps(CudaTransformerModel m, ILoraAdapter? ad)
        {
            var rows = new List<float[]>();
            using var kv = m.CreateKvCache(64);
            using (m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), 0, kv, ad)) { }
            for (int i = 0; i < decode.Length; i++)
            {
                using ITensor t = m.Forward([decode[i]], [prompt.Length + i], 0, kv, ad);
                var f = new float[Vocab];
                new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * Vocab, Vocab).CopyTo(f);
                rows.Add(f);
            }
            return rows;
        }

        var control = Steps(runtime, null);
        Assert.True(runtime.GraphReplayCount > 0 || runtime.GraphCaptureCount > 0, "the control never used a decode graph: UseGraphCapture was not engaged, so this test proves nothing");
        int replays = runtime.GraphReplayCount, captures = runtime.GraphCaptureCount, eager = runtime.EagerDecodeCount;
        var withAdapter = Steps(runtime, adapter);
        Assert.Equal(replays, runtime.GraphReplayCount);
        Assert.Equal(captures, runtime.GraphCaptureCount);
        Assert.Equal(eager + decode.Length, runtime.EagerDecodeCount);
        var oracle = Steps(merged, null);
        for (int i = 0; i < decode.Length; i++)
        {
            float moved = Worst(oracle[i], control[i]), err = Worst(oracle[i], withAdapter[i]);
            _out.WriteLine($"decode step {i}: effect {moved:E3}, adapter-vs-merged {err:E3}");
            Assert.True(moved > 5e-2f, $"step {i}: fixture too weak ({moved:E2})");
            Assert.True(err <= 0.05f * moved, $"step {i}: adapter decode vs merged {err:E3} (effect {moved:E3}): a graph replay dropped the model sites");
        }
        int before = runtime.GraphReplayCount + runtime.GraphCaptureCount;
        _ = Steps(runtime, null);
        Assert.True(runtime.GraphReplayCount + runtime.GraphCaptureCount > before, "after the adapter run the no-adapter decode must be back on the graph");
    }

    /// <summary>A zero-scale site adds exactly nothing: bit-identical to no adapter, with no delta launched.</summary>
    [SkippableFact]
    public void ZeroScale_IsBitIdenticalToNoAdapter()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (adapter, _, _) = BuildAdapter(true, true, embScale: 0f, headScale: 0f);
        using var _a = adapter;
        using var m = Build(false, null, null);
        float[] baseline = Logits(m, null), zero = Logits(m, adapter);
        Assert.True(SameBits(baseline, zero), "a scale-0 adapter changed the logits");
        Assert.Equal(0, m.ModelSiteLoraForTest.Launches);
    }

    /// <summary>One site at scale 0 leaves the other applied (the zero-scale short cut is per site).</summary>
    [SkippableFact]
    public void OneSiteAtScaleZero_OtherSiteStillApplies()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (adapter, _, dH) = BuildAdapter(true, true, embScale: 0f, headScale: 0.75f);
        using var _a = adapter;
        using var runtime = Build(false, null, null);
        using var merged = Build(false, null, dH);
        float err = Worst(Logits(merged, null), Logits(runtime, adapter)), moved = Worst(Logits(merged, null), Logits(runtime, null));
        Assert.True(moved > 5e-2f, "fixture");
        Assert.True(err <= 0.05f * moved, $"head still applies with the embedding at scale 0: {err:E3} (effect {moved:E3})");
    }

    /// <summary>A repeated forward of the same adapter does not re-stage and a second adapter does not disturb the first.</summary>
    [SkippableFact]
    public void TwoAdapters_AreIndependent_AndRepeatable()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (a1, _, _) = BuildAdapter(true, true);
        var (a2, _, _) = BuildAdapter(true, true, embScale: 0.5f, headScale: 2.5f);
        using var _1 = a1; using var _2 = a2;
        using var m = Build(false, null, null);
        float[] r1 = Logits(m, a1), r2 = Logits(m, a2), r1b = Logits(m, a1);
        Assert.True(SameBits(r1, r1b), "same adapter, different result after another adapter ran");
        Assert.True(Worst(r1, r2) > 5e-2f, "two adapters with different scales gave the same logits");
    }

    /// <summary>ForwardBatch: each request's own adapter (an adapter-less request stays the base model).</summary>
    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (adapter, dE, dH) = BuildAdapter(true, true);
        using var _a = adapter;
        int[] tA = [1, 5, 129, 3], tB = [2, 4, 6, 8, 10];
        using var runtime = Build(false, null, null);
        using var merged = Build(false, dE, dH);
        using var k0 = runtime.CreateKvCache(64); using var k1 = runtime.CreateKvCache(64);
        var batch = runtime.ForwardBatch([
            new() { TokenIds = tA, Positions = Enumerable.Range(0, tA.Length).ToArray(), KvCache = k0, Adapter = adapter },
            new() { TokenIds = tB, Positions = Enumerable.Range(0, tB.Length).ToArray(), KvCache = k1 }], 0);
        float[] Last(ITensor t) { var f = new float[Vocab]; new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * Vocab, Vocab).CopyTo(f); return f; }
        float moved = Worst(Logits(merged, null, tA), Logits(runtime, null, tA));
        float errA = Worst(Logits(merged, null, tA), Last(batch[0])), errB = Worst(Logits(runtime, null, tB), Last(batch[1]));
        foreach (var t in batch) t.Dispose();
        _out.WriteLine($"batch: adapter request {errA:E3} (effect {moved:E3}), adapter-less request {errB:E3}");
        Assert.True(moved > 5e-2f, "fixture");
        Assert.True(errA <= 0.05f * moved, $"adapter request vs merged: {errA:E3}");
        Assert.True(errB <= 1e-3f, $"adapter-less request must stay the base model: {errB:E3}");
    }

    /// <summary>One wrong behaviour per site, each must move the logits clearly away from the merged oracle while the correct run stays within tolerance of it.</summary>
    [SkippableTheory]
    [InlineData("DropEmbedding", true)]
    [InlineData("EmbeddingWrongToken", true)]
    [InlineData("EmbeddingRowMajor", true)]
    [InlineData("EmbeddingWrongARank", true)]
    [InlineData("ScaleIgnored", true)]
    [InlineData("ApplyTwice", true)]
    [InlineData("DropHead", false)]
    [InlineData("HeadWrongARank", false)]
    [InlineData("ScaleIgnored", false)]
    [InlineData("ApplyTwice", false)]
    public void Mutants_AreCaught(string mutantName, bool embedding)
    {
        var mutant = Enum.Parse<CudaModelSiteLora.Mutant>(mutantName);
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (adapter, dE, dH) = BuildAdapter(embedding, !embedding);
        using var _a = adapter;
        using var runtime = Build(false, null, null);
        using var merged = Build(false, embedding ? dE : null, embedding ? null : dH);
        float[] expected = Logits(merged, null);
        float good = Worst(expected, Logits(runtime, adapter)), moved = Worst(expected, Logits(runtime, null));
        runtime.ModelSiteLoraForTest.Mutation = mutant;
        float bad = Worst(expected, Logits(runtime, adapter));
        runtime.ModelSiteLoraForTest.Mutation = CudaModelSiteLora.Mutant.None;
        _out.WriteLine($"{mutant} ({(embedding ? "embedding" : "head")}): correct {good:E3}, mutant {bad:E3}, effect {moved:E3}");
        Assert.True(good <= 0.05f * moved, $"unmutated run is not within tolerance ({good:E3}, effect {moved:E3})");
        Assert.True(bad > 0.2f * moved && bad > 4f * good, $"mutant {mutant} was not caught: {bad:E3} vs correct {good:E3} (effect {moved:E3})");
    }

    private static ModelConfig Gemma(ModelConfig c) => c with
    {
        Architecture = Architecture.Gemma, EmbeddingScale = MathF.Sqrt(Hidden), ActivationFunction = ActivationFunction.GELUTanh,
    };

    /// <summary>
    /// Gemma 1 on the F32 dense forward (<c>ForwardGemmaF32</c>): the embedding is scaled by sqrt(hidden) after the lookup and the adapter's delta joins BEFORE that scale (peft adds it at the embedding module's output;
    /// the merged-weights model scales <c>W + dW</c>). The after-scale mutant adds the unscaled delta and must differ by an order of magnitude; the up factor read with the wrong stride must too.
    /// </summary>
    [SkippableTheory]
    [InlineData("None", false)]
    [InlineData("EmbeddingAfterScale", true)]
    [InlineData("EmbeddingWrongARank", true)]
    [InlineData("DropEmbedding", true)]
    public void GemmaF32_EmbeddingJoinsBeforeTheEmbeddingScale(string mutantName, bool mutated)
    {
        var mutant = Enum.Parse<CudaModelSiteLora.Mutant>(mutantName);
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (adapter, dE, _) = BuildAdapter(true, false);
        using var _a = adapter;
        using var runtime = Build(false, null, null, configure: Gemma);
        using var merged = Build(false, dE, null, configure: Gemma);
        float[] expected = Logits(merged, null), baseline = Logits(runtime, null);
        float moved = Worst(expected, baseline);
        runtime.ModelSiteLoraForTest.Mutation = mutant;
        float got = Worst(expected, Logits(runtime, adapter));
        runtime.ModelSiteLoraForTest.Mutation = CudaModelSiteLora.Mutant.None;
        _out.WriteLine($"Gemma F32 {mutant}: deviates {got:E3} from the merged oracle, effect {moved:E3}");
        Assert.True(moved > 5e-2f, $"fixture too weak: {moved:E2}");
        if (!mutated) Assert.True(got <= 0.05f * moved, $"Gemma F32 runtime vs merged {got:E3} (effect {moved:E3})");
        else Assert.True(got > 0.2f * moved, $"mutant {mutant} not caught on the Gemma F32 path: {got:E3} (effect {moved:E3})");
    }

    /// <summary>Refusals are by name and before any compute: wrong vocab, and a DoRA magnitude on a LAYER site (DoRA at the model sites runs, #2333; layer sites stay refused, #2375).</summary>
    [SkippableFact]
    public void WrongShapeAndLayerSiteDora_AreRefusedByName()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        using var m = Build(false, null, null);
        using var wrong = ModelSiteLoraFixture.Build("wrong", Vocab + 7, Hidden, true, false);
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(wrong));
        Assert.Contains("embed_tokens", ex.Message, StringComparison.Ordinal);
        // a magnitude on a layer site, next to a clean model-site pair: refused (the model sites alone would have been accepted)
        using var kit = new ModelSiteLoraKit(Vocab, Hidden, true, true, dora: true);
        Assert.Null(Record.Exception(() => m.RequireAdapterAcceptable(kit.Adapter)));   // model-site-only DoRA is accepted
        using var kit2 = new ModelSiteLoraKit(Vocab, Hidden, true, true, dora: true);   // fresh adapter: admission is cached per instance
        int qOut = Heads * HeadDim;
        kit2.Adapter.AddLayerWeights(0, "self_attn.q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(qOut * 2), LoraAdapter.AllocAligned(2 * Hidden), Hidden, qOut, MagnitudeHandle: LoraAdapter.AllocAligned(qOut)));
        var ex2 = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(kit2.Adapter));
        Assert.Contains("DoRA", ex2.Message, StringComparison.OrdinalIgnoreCase);
    }

    // ---- DoRA at the model sites (#2333 phase 2) -------------------------------------------------------------------------------------------------------------------------------------------------------
    // Oracle: the SAME host on a model whose table / head is rebuilt as g (.) (W + dW) in double (ModelSiteLoraKit.DoraMerge*, independent of ModelSiteDora and of every kernel; peft DoraEmbeddingVariant /
    // DoraLinearVariant). Magnitudes are spread 0.6..2.4 so g is far from 1: a dropped g moves the logits by an order of magnitude.

    private static (ModelSiteLoraKit Kit, Func<float[], float[]>? EmbFn, Func<float[], float[]>? HeadFn) DoraKit(bool embed, bool head, float embScale = 1.5f, float headScale = 0.75f)
    {
        var kit = new ModelSiteLoraKit(Vocab, Hidden, embed, head, embRank: 5, embScale: embScale, headRank: 3, headScale: headScale, amp: 0.3f, seed: 11, dora: true);
        return (kit, embed ? t => kit.DoraMergeEmbedding(t, Vocab, Hidden) : null, head ? t => kit.DoraMergeHead(t, Vocab, Hidden) : null);
    }

    private void AssertDoraMatchesMerged(bool embed, bool head, string tag, float embScale = 1.5f, float headScale = 0.75f)
    {
        var (kit, eFn, hFn) = DoraKit(embed, head, embScale, headScale);
        using var _k = kit;
        using var runtime = Build(false, null, null);
        using var merged = Build(false, null, null, embFn: eFn, headFn: hFn);
        float[] expected = Logits(merged, null), actual = Logits(runtime, kit.Adapter), baseline = Logits(runtime, null);
        float moved = Worst(expected, baseline), err = Worst(expected, actual);
        _out.WriteLine($"{tag}: effect {moved:E3}, runtime-vs-merged-DoRA {err:E3}, bounce bytes {runtime.ModelSiteLoraForTest.LastDoraBounceBytes}");
        Assert.True(moved > 5e-2f, $"fixture too weak: the DoRA adapter moves the logits by only {moved:E2}");
        Assert.True(err <= 0.05f * moved, $"{tag}: runtime vs merged DoRA {err:E3} (effect {moved:E3})");
    }

    [SkippableFact] public void Dora_EmbeddingAndHead_MatchMergedDoraWeights() { Skip.IfNot(Gate(out _), "No CUDA GPU / PTX"); AssertDoraMatchesMerged(true, true, "DoRA both"); }
    [SkippableFact] public void Dora_EmbeddingOnly_MatchesMergedDoraWeights() { Skip.IfNot(Gate(out _), "No CUDA GPU / PTX"); AssertDoraMatchesMerged(true, false, "DoRA embedding only"); }
    [SkippableFact] public void Dora_HeadOnly_MatchesMergedDoraWeights() { Skip.IfNot(Gate(out _), "No CUDA GPU / PTX"); AssertDoraMatchesMerged(false, true, "DoRA head only"); }

    /// <summary>DoRA at scale 0 is NOT the base path (peft): g = m / ||W|| still rescales every feature. The oracle is the merged table g (.) W; the base model must differ from it.</summary>
    [SkippableFact]
    public void Dora_AtScaleZero_StillRescalesByMagnitudeOverNorm()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        AssertDoraMatchesMerged(true, true, "DoRA scale 0", embScale: 0f, headScale: 0f);
    }

    /// <summary>The g vector is built once per adapter (admission) and reused by every later forward, and the transient device-to-host table copy is exactly the two stored tables.</summary>
    [SkippableFact]
    public void Dora_GIsBuiltOncePerAdapter()
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (kit, _, _) = DoraKit(true, true);
        using var _k = kit;
        using var runtime = Build(false, null, null);
        _ = Logits(runtime, kit.Adapter);
        long first = runtime.ModelSiteLoraForTest.LastDoraBounceBytes;
        Assert.Equal((long)Vocab * Hidden * (sizeof(float) + sizeof(ushort)), first);   // this fixture's device tables (F32 embedding, F16 head), each copied once
        _ = Logits(runtime, kit.Adapter);
        Assert.Equal(first, runtime.ModelSiteLoraForTest.LastDoraBounceBytes);   // not recomputed
    }

    /// <summary>Wrong g must be caught: dropped (plain LoRA), shifted by one feature, in reverse order. Each at both sites.</summary>
    [SkippableTheory]
    [InlineData("DropDoraScale", true)]
    [InlineData("DoraShiftedG", true)]
    [InlineData("DoraReversedG", true)]
    [InlineData("DropDoraScale", false)]
    [InlineData("DoraShiftedG", false)]
    [InlineData("DoraReversedG", false)]
    public void Dora_Mutants_AreCaught(string mutantName, bool embedding)
    {
        var mutant = Enum.Parse<CudaModelSiteLora.Mutant>(mutantName);
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (kit, eFn, hFn) = DoraKit(embedding, !embedding);
        using var _k = kit;
        using var runtime = Build(false, null, null);
        using var merged = Build(false, null, null, embFn: eFn, headFn: hFn);
        float[] expected = Logits(merged, null);
        float good = Worst(expected, Logits(runtime, kit.Adapter)), moved = Worst(expected, Logits(runtime, null));
        runtime.ModelSiteLoraForTest.Mutation = mutant;
        float bad = Worst(expected, Logits(runtime, kit.Adapter));
        runtime.ModelSiteLoraForTest.Mutation = CudaModelSiteLora.Mutant.None;
        _out.WriteLine($"{mutant} ({(embedding ? "embedding" : "head")}): correct {good:E3}, mutant {bad:E3}, effect {moved:E3}");
        Assert.True(good <= 0.05f * moved, $"unmutated run is not within tolerance ({good:E3}, effect {moved:E3})");
        Assert.True(bad > 0.2f * moved && bad > 4f * good, $"mutant {mutant} was not caught: {bad:E3} vs correct {good:E3} (effect {moved:E3})");
    }

    // ---- zero-norm rows at the model sites (#2375): the shared DoraGRule, same cases as the CPU and Vulkan hosts ---------------------------------------------------------------------------------------------

    private const int ZeroIdx = 3;

    /// <summary>Head: vocab row <see cref="ZeroIdx"/>; embedding: hidden column <see cref="ZeroIdx"/>. The base is zeroed there (both models), the adapter's delta there too, so the effective row is exactly zero.</summary>
    private (ModelSiteLoraKit Kit, Func<float[], float[]> BaseFn, Func<float[], float[]> MergedFn, int Count, float Median) ZeroRig(bool embedding, double frac)
    {
        var kit = new ModelSiteLoraKit(Vocab, Hidden, embedding, !embedding, embRank: 5, embScale: 1.5f, headRank: 3, headScale: 0.75f, amp: 0.3f, seed: 11, dora: true);
        string site = embedding ? LoraAdapter.EmbedTokensSite : LoraAdapter.LmHeadSite;
        var w = kit.Adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value;
        int n = embedding ? Hidden : Vocab;
        unsafe
        {
            for (int k = 0; k < w.SiteRank; k++) ((float*)w.AHandle)[ZeroIdx * w.SiteRank + k] = 0f;
            var mag = (float*)(embedding ? kit.EmbMagnitude : kit.HeadMagnitude);
            var others = Enumerable.Range(0, n).Where(r => r != ZeroIdx).Select(r => mag[r]).OrderBy(x => x).ToArray();
            float median = others[others.Length / 2];
            mag[ZeroIdx] = (float)(frac * median);
            if (embedding) { var d = kit.EmbDelta!; for (int t = 0; t < Vocab; t++) d[t * Hidden + ZeroIdx] = 0f; }
            else { var d = kit.HeadDelta!; for (int i = 0; i < Hidden; i++) d[ZeroIdx * Hidden + i] = 0f; }
            Func<float[], float[]> zero = embedding
                ? t => { var o = (float[])t.Clone(); for (int r = 0; r < Vocab; r++) o[r * Hidden + ZeroIdx] = 0f; return o; }
                : t => { var o = (float[])t.Clone(); for (int i = 0; i < Hidden; i++) o[ZeroIdx * Hidden + i] = 0f; return o; };
            Func<float[], float[]> merged = embedding ? t => kit.DoraMergeEmbedding(zero(t), Vocab, Hidden) : t => kit.DoraMergeHead(zero(t), Vocab, Hidden);
            return (kit, zero, merged, n, median);
        }
    }

    /// <summary>m = 0 and m = 0.4 % of the median magnitude (the magnitudes sit at 0.6..2.4 x the norm, so this is below the 1 % rule at any row): accepted with g = 1, equal to the merged oracle.</summary>
    [SkippableTheory]
    [InlineData(true, 0.0)] [InlineData(true, 0.004)] [InlineData(false, 0.0)] [InlineData(false, 0.004)]
    public void Dora_ZeroNormRow_SmallOrZeroMagnitude_IsAccepted_AndMatchesTheMergedOracle(bool embedding, double frac)
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (kit, zero, mergedFn, _, _) = ZeroRig(embedding, frac);
        using var _k = kit;
        using var runtime = Build(false, null, null, embFn: embedding ? zero : null, headFn: embedding ? null : zero);
        using var merged = Build(false, null, null, embFn: embedding ? mergedFn : null, headFn: embedding ? null : mergedFn);
        using var baseOnly = Build(false, null, null, embFn: embedding ? zero : null, headFn: embedding ? null : zero);
        float[] expected = Logits(merged, null), actual = Logits(runtime, kit.Adapter), baseline = Logits(baseOnly, null);
        float moved = Worst(expected, baseline), err = Worst(expected, actual);
        _out.WriteLine($"{(embedding ? "embedding column" : "head row")} {ZeroIdx} zero, m = {frac:P1} of the median magnitude: effect {moved:E3}, runtime-vs-merged-DoRA {err:E3}");
        Assert.True(moved > 5e-2f, $"fixture too weak ({moved:E2})");
        Assert.True(err <= 0.05f * moved, $"zero-norm row mishandled: runtime vs merged {err:E3} (effect {moved:E3})");
        // Negative control: the pre-fix rule (any zero-norm row refused) fails this very case, so the assertions above can fail.
        DotLLM.Models.Architectures.DoraGRule.Mutant = DotLLM.Models.Architectures.DoraGRule.ZeroRowMutant.RefuseAllZeroRows;
        try
        {
            var (kit2, zero2, _, _, _) = ZeroRig(embedding, frac);
            using var _k2 = kit2;
            using var rt2 = Build(false, null, null, embFn: embedding ? zero2 : null, headFn: embedding ? null : zero2);
            Assert.Throws<LoraNotSupportedException>(() => Logits(rt2, kit2.Adapter));
        }
        finally { DotLLM.Models.Architectures.DoraGRule.Mutant = DotLLM.Models.Architectures.DoraGRule.ZeroRowMutant.None; }
    }

    /// <summary>m = 50 % of the median magnitude on a zero effective row: refused by name at admission as a client error (LoraNotSupportedException), never applied.</summary>
    [SkippableTheory]
    [InlineData(true)] [InlineData(false)]
    public void Dora_ZeroNormRow_LargeMagnitude_IsRefusedByName(bool embedding)
    {
        Skip.IfNot(Gate(out _), "No CUDA GPU / PTX");
        var (kit, zero, _, _, _) = ZeroRig(embedding, 0.5);
        using var _k = kit;
        using var runtime = Build(false, null, null, embFn: embedding ? zero : null, headFn: embedding ? null : zero);
        var ex = Assert.Throws<LoraNotSupportedException>(() => Logits(runtime, kit.Adapter));
        _out.WriteLine(ex.Message);
        Assert.Contains($"row {ZeroIdx}", ex.Message); Assert.Contains("does not belong to this model", ex.Message);
        // Negative control: a too-permissive rule (accept any magnitude) does not refuse, so the Assert.Throws above is what catches it.
        DotLLM.Models.Architectures.DoraGRule.Mutant = DotLLM.Models.Architectures.DoraGRule.ZeroRowMutant.AcceptAnyMagnitude;
        try
        {
            var (kit2, zero2, _, _, _) = ZeroRig(embedding, 0.5);
            using var _k2 = kit2;
            using var rt2 = Build(false, null, null, embFn: embedding ? zero2 : null, headFn: embedding ? null : zero2);
            _ = Logits(rt2, kit2.Adapter);   // must not throw under the wrong rule
        }
        finally { DotLLM.Models.Architectures.DoraGRule.Mutant = DotLLM.Models.Architectures.DoraGRule.ZeroRowMutant.None; }
    }
}
