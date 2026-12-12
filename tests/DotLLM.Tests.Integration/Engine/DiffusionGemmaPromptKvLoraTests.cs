using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Engine;

/// <summary>
/// LoRA x DiffusionGemma prompt-KV (#2143). The PKV fast path used to be switched off whenever an adapter was active, and the
/// server diffusion route refused the adapter outright. The adapter now rides the PKV prefill (adapter-applied prompt K/V) and
/// every canvas-only decode, so the fast path is a pure optimisation under an adapter exactly as it is without one.
/// CPU only, deterministic, on the self-contained synthetic diffusion-gemma fixture (no checkpoint).
/// </summary>
/// <remarks>
/// The reference is the cacheless unified <c>[prompt | canvas]</c> forward with the adapter applied. Each test also runs a
/// plausible WRONG arrangement on the same data (prefill without the adapter, or decode without it) and asserts it differs, so
/// the equivalence assertions are shown able to fail (substitution method).
/// </remarks>
public sealed class DiffusionGemmaPromptKvLoraTests
{
    private readonly ITestOutputHelper _out;

    public DiffusionGemmaPromptKvLoraTests(ITestOutputHelper output) => _out = output;

    private static readonly SyntheticGemma4Config Cfg = SyntheticGemma4Gguf.Tiny;

    /// <summary>
    /// A deterministic rank-4 adapter over q/k/v/o of every layer (the global layer is V-less, so no v_proj there). Large enough
    /// that it moves the canvas argmax, which the generation tests rely on.
    /// </summary>
    private static unsafe LoraAdapter BuildAdapter(string name, uint seed, float alpha = 16f, int rank = 4)
    {
        var rng = new Random((int)seed);
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj", "k_proj", "v_proj", "o_proj"]);
        for (int layer = 0; layer < Cfg.BlockCount; layer++)
        {
            bool global = (layer + 1) % Cfg.GlobalLayerStride == 0;
            int headDim = global ? Cfg.GlobalHeadDim : Cfg.SlidingHeadDim;
            int kvHeads = global ? Cfg.GlobalKvHeads : Cfg.SlidingKvHeads;
            int qOut = Cfg.HeadCount * headDim;
            int kvOut = kvHeads * headDim;
            void Add(string proj, int inDim, int outDim)
            {
                nint b = LoraAdapter.AllocAligned((long)inDim * rank);
                nint a = LoraAdapter.AllocAligned((long)rank * outDim);
                var bs = new Span<float>((void*)b, inDim * rank);
                var asp = new Span<float>((void*)a, rank * outDim);
                for (int i = 0; i < bs.Length; i++) bs[i] = (float)((rng.NextDouble() * 2 - 1) * 0.25);
                for (int i = 0; i < asp.Length; i++) asp[i] = (float)((rng.NextDouble() * 2 - 1) * 0.25);
                adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
            }
            Add("q_proj", Cfg.HiddenSize, qOut);
            Add("k_proj", Cfg.HiddenSize, kvOut);
            if (!global) Add("v_proj", Cfg.HiddenSize, kvOut);
            Add("o_proj", qOut, Cfg.HiddenSize);
        }
        return adapter;
    }

    private sealed class Fixture : IDisposable
    {
        public readonly string Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"syn_diffgemma_pkvlora_{Guid.NewGuid():N}.gguf");
        public IModel Model = null!;
        public ModelConfig Config = null!;
        public DotLLM.Tokenizers.ITokenizer Tok = null!;
        private IDisposable? _gguf;

        public static Fixture Load()
        {
            var f = new Fixture();
            SyntheticGemma4Gguf.WriteDiffusionGemma(f.Path);
            var (model, gguf, config) = ModelLoader.LoadFromGguf(f.Path, ThreadingConfig.SingleThreaded);
            f._gguf = gguf;
            f.Model = model;
            f.Config = config;
            f.Tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
            return f;
        }

        public void Dispose()
        {
            (Model as IDisposable)?.Dispose();
            _gguf?.Dispose();
            try { File.Delete(Path); } catch { /* best-effort */ }
        }
    }

    private static unsafe float[] Copy(ITensor t, long rowOffset, int rows, int vocab)
    {
        var o = new float[rows * vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer + rowOffset * vocab, rows * vocab).CopyTo(o);
        return o;
    }

    private static float MaxDelta(float[] a, float[] b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    private static readonly int[] Prompt = [2, 17, 42, 99, 7];
    private const int C = 6;

    /// <summary>Canvas logits of one zero-SC step: the unified forward (reference) and the PKV pair with independent prefill / decode adapters.</summary>
    private static unsafe (float[] Unified, float[] Pkv) OneStep(IModel model, ModelConfig config, ILoraAdapter? unifiedAdapter, ILoraAdapter? prefillAdapter, ILoraAdapter? decodeAdapter)
    {
        int p = Prompt.Length, vocab = config.VocabSize, maskId = config.DiffusionConfig!.MaskTokenId;
        int[] seq = new int[p + C], pos = new int[p + C];
        Array.Copy(Prompt, seq, p);
        for (int i = p; i < seq.Length; i++) seq[i] = maskId;
        for (int i = 0; i < seq.Length; i++) pos[i] = i;

        model.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f);
        float[] unified;
        using (ITensor t = model.Forward(seq, pos, -1, null, unifiedAdapter, AttentionMaskSpec.Hybrid(p)))
            unified = Copy(t, p, C, vocab);

        using var store = new DiffusionPromptKvStore(config.NumLayers);
        int[] promptPos = new int[p];
        for (int i = 0; i < p; i++) promptPos[i] = i;
        model.DiffusionPrefillPromptKv(Prompt, promptPos, store, prefillAdapter);
        int[] canvasTok = new int[C], canvasPos = new int[C];
        for (int i = 0; i < C; i++) { canvasTok[i] = maskId; canvasPos[i] = p + i; }
        float[] pkv;
        using (ITensor t = model.DiffusionDecodeWithPromptKv(canvasTok, canvasPos, -1, store, decodeAdapter))
            pkv = Copy(t, 0, C, vocab);
        return (unified, pkv);
    }

    /// <summary>PKV prefill + decode under an adapter reproduce the cacheless adapter-applied forward; the adapter measurably acts; each half alone is not enough.</summary>
    [Fact]
    public void PkvUnderAdapter_MatchesUnifiedAdapterForward_AndEachHalfIsLoadBearing()
    {
        using var f = Fixture.Load();
        using var adapter = BuildAdapter("a", 11);
        Assert.True(f.Model.SupportsDiffusionPromptKv);

        var (unified, pkv) = OneStep(f.Model, f.Config, adapter, adapter, adapter);
        float match = MaxDelta(unified, pkv);
        _out.WriteLine($"[pkv+lora] adapter PKV vs adapter unified maxDelta={match:E3}");
        Assert.True(match <= 1e-4f, $"PKV under an adapter must match the adapter-applied unified forward (maxDelta={match:E3}).");

        // The adapter acts at all: base unified differs from adapter unified.
        var (baseUnified, basePkv) = OneStep(f.Model, f.Config, null, null, null);
        float acts = MaxDelta(unified, baseUnified);
        _out.WriteLine($"[pkv+lora] adapter vs base (unified) maxDelta={acts:E3}");
        Assert.True(acts > 1e-2f, $"fixture adapter must visibly move the logits (maxDelta={acts:E3}); otherwise the match above proves nothing.");
        Assert.True(MaxDelta(baseUnified, basePkv) <= 1e-4f, "control: base PKV still matches base unified.");

        // Substitution mutants: prefill without the adapter (prompt K/V are the base ones) and decode without it.
        var (_, prefillDropped) = OneStep(f.Model, f.Config, adapter, null, adapter);
        var (_, decodeDropped) = OneStep(f.Model, f.Config, adapter, adapter, null);
        float d1 = MaxDelta(unified, prefillDropped), d2 = MaxDelta(unified, decodeDropped);
        _out.WriteLine($"[pkv+lora] mutants: prefill-dropped maxDelta={d1:E3}  decode-dropped maxDelta={d2:E3}");
        Assert.True(d1 > 1e-3f, "dropping the adapter on the PKV prefill must be detected (prompt K/V carry the adapter).");
        Assert.True(d2 > 1e-3f, "dropping the adapter on the PKV decode must be detected.");
    }

    /// <summary>A deterministic adapter over the dense (shared-expert-width) gate/up/down and/or EVERY routed expert's gate/up/down of every layer (#2143). No attention sites.</summary>
    private static unsafe LoraAdapter BuildFfnAdapter(string name, uint seed, bool dense, bool experts, int rank = 4, float alpha = 16f, float amp = 0.25f)
    {
        var rng = new Random((int)seed);
        var adapter = new LoraAdapter(name, rank, alpha, ["gate_proj", "up_proj", "down_proj"]);
        void Add(int layer, string proj, int inDim, int outDim)
        {
            nint b = LoraAdapter.AllocAligned((long)inDim * rank);
            nint a = LoraAdapter.AllocAligned((long)rank * outDim);
            var bs = new Span<float>((void*)b, inDim * rank);
            var asp = new Span<float>((void*)a, rank * outDim);
            for (int i = 0; i < bs.Length; i++) bs[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
            for (int i = 0; i < asp.Length; i++) asp[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        for (int layer = 0; layer < Cfg.BlockCount; layer++)
        {
            if (dense)
            {
                Add(layer, "gate_proj", Cfg.HiddenSize, Cfg.DenseFeedForward);
                Add(layer, "up_proj", Cfg.HiddenSize, Cfg.DenseFeedForward);
                Add(layer, "down_proj", Cfg.DenseFeedForward, Cfg.HiddenSize);
            }
            if (experts)
                for (int e = 0; e < Cfg.ExpertCount; e++)
                {
                    Add(layer, $"mlp.experts.{e}.gate_proj", Cfg.HiddenSize, Cfg.ExpertFeedForward);
                    Add(layer, $"mlp.experts.{e}.up_proj", Cfg.HiddenSize, Cfg.ExpertFeedForward);
                    Add(layer, $"mlp.experts.{e}.down_proj", Cfg.ExpertFeedForward, Cfg.HiddenSize);
                }
        }
        return adapter;
    }

    /// <summary>
    /// The FFN sites ride the PKV pair too (the attention-only adapters above leave them untested): the dense gate/up/down and the per-expert gate/up/down each reproduce the
    /// adapter-applied unified forward through prefill + decode, measurably act, and dropping the adapter on either half is detected (prompt K/V of later layers and the
    /// canvas rows both depend on the FFN output).
    /// </summary>
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void PkvUnderFfnAdapter_MatchesUnifiedAdapterForward_AndEachHalfIsLoadBearing(bool dense, bool experts)
    {
        using var f = Fixture.Load();
        using var adapter = BuildFfnAdapter("ffn", 23, dense, experts);
        Assert.True(f.Config.Moe is { NumExperts: > 1 }, "fixture must have routed experts for the expert case to be meaningful.");

        var (unified, pkv) = OneStep(f.Model, f.Config, adapter, adapter, adapter);
        var (baseUnified, _) = OneStep(f.Model, f.Config, null, null, null);
        float match = MaxDelta(unified, pkv), acts = MaxDelta(unified, baseUnified);
        _out.WriteLine($"[pkv+ffn-lora dense={dense} experts={experts}] match maxDelta={match:E3}  acts maxDelta={acts:E3}");
        Assert.True(acts > 1e-3f, $"the FFN adapter must visibly move the logits (maxDelta={acts:E3}); otherwise the match proves nothing.");
        Assert.True(match <= 1e-4f, $"PKV under an FFN adapter must match the adapter-applied unified forward (maxDelta={match:E3}).");

        var (_, prefillDropped) = OneStep(f.Model, f.Config, adapter, null, adapter);
        var (_, decodeDropped) = OneStep(f.Model, f.Config, adapter, adapter, null);
        float d1 = MaxDelta(unified, prefillDropped), d2 = MaxDelta(unified, decodeDropped);
        _out.WriteLine($"[pkv+ffn-lora dense={dense} experts={experts}] mutants: prefill-dropped={d1:E3}  decode-dropped={d2:E3}");
        Assert.True(d1 > 1e-4f, "dropping the FFN adapter on the PKV prefill must be detected.");
        Assert.True(d2 > 1e-3f, "dropping the FFN adapter on the PKV decode must be detected.");
    }

    /// <summary>A refused adapter fails BEFORE the store is touched: a previously captured prompt K/V survives (same length, same buffers, same decode logits), even when the refused call carries a longer prompt that would have regrown and freed the buffers.</summary>
    [Fact]
    public unsafe void Prefill_WithARefusedAdapter_LeavesThePreviousStoreUntouched()
    {
        using var f = Fixture.Load();
        using var store = new DiffusionPromptKvStore(f.Config.NumLayers);
        int maskId = f.Config.DiffusionConfig!.MaskTokenId, vocab = f.Config.VocabSize, p = Prompt.Length;
        int[] promptPos = Enumerable.Range(0, p).ToArray();
        int[] canvasTok = Enumerable.Repeat(maskId, C).ToArray(), canvasPos = Enumerable.Range(p, C).ToArray();
        f.Model.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f);
        f.Model.DiffusionPrefillPromptKv(Prompt, promptPos, store, null);
        float[] before;
        using (ITensor t = f.Model.DiffusionDecodeWithPromptKv(canvasTok, canvasPos, -1, store, null)) before = Copy(t, 0, C, vocab);
        nint k0 = (nint)store.Keys(0), v0 = (nint)store.Values(0);
        float key0 = store.Keys(0)[0];

        // Refused by construction: a projection name no apply site exists for, and a wrong shape on a real site.
        using var unknownSite = new LoraAdapter("bad-site", 2, 1f, ["q_proj"]);
        unknownSite.AddLayerWeights(0, "bogus_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(2L * Cfg.HiddenSize), LoraAdapter.AllocAligned(2L * Cfg.HiddenSize), Cfg.HiddenSize, Cfg.HiddenSize));
        using var wrongShape = new LoraAdapter("bad-shape", 2, 1f, ["q_proj"]);
        wrongShape.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(2L * 7), LoraAdapter.AllocAligned(2L * Cfg.HiddenSize), Cfg.HiddenSize + 3, 7));
        int[] longer = Enumerable.Repeat(5, p + 9).ToArray(), longerPos = Enumerable.Range(0, p + 9).ToArray();
        foreach (var bad in new LoraAdapter[] { unknownSite, wrongShape })
        {
            Assert.ThrowsAny<Exception>(() => f.Model.DiffusionPrefillPromptKv(longer, longerPos, store, bad));
            Assert.Equal(p, store.PromptLen);
            Assert.Equal(k0, (nint)store.Keys(0));
            Assert.Equal(v0, (nint)store.Values(0));
            Assert.Equal(key0, store.Keys(0)[0]);
        }
        float[] after;
        using (ITensor t = f.Model.DiffusionDecodeWithPromptKv(canvasTok, canvasPos, -1, store, null)) after = Copy(t, 0, C, vocab);
        Assert.Equal(before, after);
    }

    /// <summary>
    /// Admission checks shapes, not only site names (#2135 / #2143): the scheduler admits an adapter through this hook, and the server resolves the adapter before it binds the
    /// model, so after a swap an adapter validated for ANOTHER model can arrive. It must be refused at admission (a refusal), not fail inside a batch with its co-batched requests.
    /// </summary>
    [Fact]
    public void RequireAdapterAcceptable_RefusesAnAdapterBuiltForAnotherModel_AndAcceptsOneOfThisModel()
    {
        using var f = Fixture.Load();
        using var mine = BuildAdapter("mine", 11);
        f.Model.RequireAdapterAcceptable(mine);   // same dims as the loaded model: accepted
        using var other = new LoraAdapter("other-model", 2, 1f, ["q_proj"]);
        other.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(2L * 7), LoraAdapter.AllocAligned(2L * (Cfg.HiddenSize + 3)), Cfg.HiddenSize + 3, 7));
        Assert.False(other.IsCompatible(f.Config));
        Assert.Throws<LoraNotSupportedException>(() => f.Model.RequireAdapterAcceptable(other));
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(f.Model, other));
    }

    private static int[] Generate(Fixture f, ILoraAdapter? adapter, bool pkv, int canvas = 8, int steps = 6, int? target = null, int[]? prompt = null)
    {
        var diff = f.Config.DiffusionConfig! with { CanvasLength = canvas, MaxDenoisingSteps = steps, TemperatureMax = 0f, TemperatureMin = 0f };
        var gen = new DiffusionTextGenerator(f.Model, f.Tok, diffusionConfig: diff, enablePromptKv: pkv);
        return gen.Generate(prompt ?? [2, 17, 42, 99, 123, 6], target, adapter: adapter).GeneratedTokenIds;
    }

    /// <summary>Full generation: PKV on == PKV off under an adapter (single and multi-canvas); the adapter changes the text; the PKV path really ran with it.</summary>
    [Fact]
    public void Generation_PkvOnEqualsPkvOff_UnderAdapter_SingleAndMultiCanvas()
    {
        using var f = Fixture.Load();
        using var adapter = BuildAdapter("a", 11);

        int[] baseIds = Generate(f, null, pkv: false);
        int[] offIds = Generate(f, adapter, pkv: false);
        int[] onIds = Generate(f, adapter, pkv: true);
        _out.WriteLine($"base=[{string.Join(",", baseIds)}]\noff =[{string.Join(",", offIds)}]\non  =[{string.Join(",", onIds)}]");
        Assert.Equal(offIds, onIds);
        Assert.NotEqual(baseIds, offIds);   // the adapter changes the output, so the equality above is not vacuous

        // Multi-canvas: the second block's prefix includes the first finished canvas, which was produced under the adapter.
        int[] multiOff = Generate(f, adapter, pkv: false, canvas: 6, steps: 6, target: 14, prompt: [2, 31, 58, 7]);
        int[] multiOn = Generate(f, adapter, pkv: true, canvas: 6, steps: 6, target: 14, prompt: [2, 31, 58, 7]);
        Assert.Equal(multiOff, multiOn);
    }

    /// <summary>
    /// Isolation: a PKV store is per generation. Base, adapter A and adapter B interleaved on ONE model give each the same ids as when run alone, and a
    /// base request after an adapter request is byte-identical to a base run on a fresh model (no adapter K/V, state or adapter pointer leaks).
    /// </summary>
    [Fact]
    public void Pkv_AdapterStateNeverLeaks_ToBaseOrAnotherAdapter()
    {
        using var f = Fixture.Load();
        using var a = BuildAdapter("a", 11);
        using var b = BuildAdapter("b", 29);

        int[] aloneBase, aloneA, aloneB;
        using (var g = Fixture.Load())
        {
            aloneBase = Generate(g, null, pkv: true);
        }
        using (var g = Fixture.Load()) { using var a2 = BuildAdapter("a", 11); aloneA = Generate(g, a2, pkv: true); }
        using (var g = Fixture.Load()) { using var b2 = BuildAdapter("b", 29); aloneB = Generate(g, b2, pkv: true); }

        int[] r1 = Generate(f, a, pkv: true);
        int[] r2 = Generate(f, null, pkv: true);
        int[] r3 = Generate(f, b, pkv: true);
        int[] r4 = Generate(f, null, pkv: true);
        int[] r5 = Generate(f, a, pkv: true);
        Assert.Equal(aloneA, r1);
        Assert.Equal(aloneBase, r2);
        Assert.Equal(aloneB, r3);
        Assert.Equal(aloneBase, r4);
        Assert.Equal(aloneA, r5);
        Assert.NotEqual(aloneA, aloneBase);
        Assert.NotEqual(aloneA, aloneB);   // adapters are distinguishable, so "A then B" cross-talk would show
    }

    /// <summary>A model whose PKV does not apply an adapter refuses it (never ignores it) through the default interface implementation.</summary>
    [Fact]
    public void DefaultInterfaceImplementation_RefusesANonNullAdapter_ButNullFallsThrough()
    {
        using var adapter = BuildAdapter("a", 11);
        IModel stub = new NoPkvLoraModel();
        using var store = new DiffusionPromptKvStore(1);
        Assert.Throws<LoraNotSupportedException>(() => stub.DiffusionPrefillPromptKv([1], [0], store, adapter));
        Assert.Throws<LoraNotSupportedException>(() => stub.DiffusionDecodeWithPromptKv([1], [0], -1, store, adapter));
        // null reaches the plain overload (which the stub implements as a marker)
        stub.DiffusionPrefillPromptKv([1], [0], store, adapter: null);
        Assert.True(((NoPkvLoraModel)stub).PlainPrefillCalled);
    }

    private sealed class NoPkvLoraModel : IModel
    {
        public bool PlainPrefillCalled;
        public ModelConfig Config => throw new NotImplementedException();
        public long ComputeMemoryBytes => 0;
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => throw new NotImplementedException();
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache) => throw new NotImplementedException();
        public void Dispose() { }
        public void DiffusionPrefillPromptKv(ReadOnlySpan<int> promptTokens, ReadOnlySpan<int> positions, DiffusionPromptKvStore store) => PlainPrefillCalled = true;
    }
}
