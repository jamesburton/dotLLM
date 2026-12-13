using System.Runtime.InteropServices;
using Architecture = DotLLM.Core.Configuration.Architecture;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// A tiny random dense Llama (F32 weights in unmanaged memory) every backend builds from (<c>BuildFromPrebuiltWeights</c>), plus the adapters the KV-binding scenarios use (#2359).
/// </summary>
internal sealed unsafe class DenseKvBindingFixture : IDisposable
{
    public const int Vocab = 8, Hidden = 32, Heads = 2, KvHeads = 1, HeadDim = 16, Inter = 32, Layers = 2, MaxSeq = 16;

    private readonly List<nint> _allocs = new();
    public ModelConfig Config { get; }
    public TransformerWeights Weights { get; }
    public LoraAdapter A { get; }
    public LoraAdapter B { get; }
    public LoraAdapter Zero { get; }

    public DenseKvBindingFixture(int seed = 7)
    {
        var rng = new Random(seed);
        Config = new ModelConfig
        {
            Architecture = Architecture.Llama, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers,
            NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim, MaxSequenceLength = MaxSeq,
            AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
            RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: HeadDim, Type: RoPEType.NeoX),
            ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f, TiedEmbeddings = false, ChatTemplate = null,
        };
        nint tokenEmbed = Rand(Vocab * Hidden, rng, 0.05f);
        float[] outputNorm = Norm(Hidden, rng);
        nint output = Rand(Vocab * Hidden, rng, 0.05f);
        int qOut = Heads * HeadDim, kvOut = KvHeads * HeadDim;
        var layers = new TransformerLayerWeights[Layers];
        for (int i = 0; i < Layers; i++)
            layers[i] = new TransformerLayerWeights(
                attnNormWeight: Norm(Hidden, rng),
                qWeight: Rand(qOut * Hidden, rng, 0.05f), qQuantType: QuantizationType.F32, qOutputDim: qOut, qInputDim: Hidden,
                kWeight: Rand(kvOut * Hidden, rng, 0.05f), kQuantType: QuantizationType.F32, kOutputDim: kvOut, kInputDim: Hidden,
                vWeight: Rand(kvOut * Hidden, rng, 0.05f), vQuantType: QuantizationType.F32, vOutputDim: kvOut, vInputDim: Hidden,
                oWeight: Rand(Hidden * qOut, rng, 0.05f), oQuantType: QuantizationType.F32, oOutputDim: Hidden, oInputDim: qOut,
                ffnNormWeight: Norm(Hidden, rng),
                gateWeight: Rand(Inter * Hidden, rng, 0.05f), gateQuantType: QuantizationType.F32, gateOutputDim: Inter, gateInputDim: Hidden,
                upWeight: Rand(Inter * Hidden, rng, 0.05f), upQuantType: QuantizationType.F32, upOutputDim: Inter, upInputDim: Hidden,
                downWeight: Rand(Hidden * Inter, rng, 0.05f), downQuantType: QuantizationType.F32, downOutputDim: Hidden, downInputDim: Inter);
        Weights = TransformerWeights.CreateFromSafetensors(
            tokenEmbedWeight: tokenEmbed, tokenEmbedQt: QuantizationType.F32, vocabSize: Vocab, hiddenSize: Hidden, layers: layers,
            outputNormWeight: outputNorm, outputWeight: output, outputQt: QuantizationType.F32, outputM: Vocab, outputK: Hidden, ownedAllocations: new List<nint>());
        A = DenseSyntheticLoraAdapter.Build("A", 11, Layers, Hidden, qOut, kvOut, Inter);
        B = DenseSyntheticLoraAdapter.Build("B", 12, Layers, Hidden, qOut, kvOut, Inter);
        Zero = DenseSyntheticLoraAdapter.Build("Z", 13, Layers, Hidden, qOut, kvOut, Inter, alpha: 0f);
    }

    private nint Rand(int count, Random rng, float amp)
    {
        nint p = (nint)NativeMemory.AlignedAlloc((nuint)((long)count * sizeof(float)), 64);
        _allocs.Add(p);
        float* d = (float*)p;
        for (int i = 0; i < count; i++) d[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
        return p;
    }

    private static float[] Norm(int n, Random rng)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = 1f + ((float)rng.NextDouble() * 2f - 1f) * 0.05f;
        return a;
    }

    public void Dispose()
    {
        A.Dispose(); B.Dispose(); Zero.Dispose();
        Weights.Dispose();
        foreach (var p in _allocs) NativeMemory.AlignedFree((void*)p);
        _allocs.Clear();
    }
}

/// <summary>
/// The backend-independent contract of a dense host's KV-cache adapter binding (#2359): a cache continued (position &gt; 0) under another adapter or under the base model is
/// refused with <see cref="LoraStateConflictException"/> BEFORE any state changes; position 0 restarts; the same owner continues; a zero-scale adapter is the base model's;
/// a batch is admitted whole. Each backend's test class runs these against its own host, with the guard on and (for the mutant) off.
/// </summary>
internal sealed unsafe class DenseKvBindingScenarios(IModel model, Func<IKvCache> newKv, Action<bool> setGuardDisabled, DenseKvBindingFixture fx)
{
    private static readonly int[] Prompt = [3, 1, 4, 2];
    private static readonly int[] PromptPos = [0, 1, 2, 3];

    private void Run(IKvCache kv, int[] tokens, int firstPos, ILoraAdapter? adapter)
    {
        int[] pos = new int[tokens.Length];
        for (int i = 0; i < pos.Length; i++) pos[i] = firstPos + i;
        using ITensor t = model.Forward(tokens, pos, deviceId: -1, kv, adapter);
        var span = new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1]));
        foreach (float f in span) Assert.True(float.IsFinite(f), "non-finite logit");
    }

    private static void AssertRefused(Exception? ex, string owner, string intruder)
    {
        var c = Assert.IsType<LoraStateConflictException>(ex);
        Assert.Contains("KV cache", c.Message);
        Assert.Contains($"belongs to {owner}", c.Message);
        Assert.Contains($"cannot be continued under {intruder}", c.Message);
    }

    /// <summary>A prefilled under A, continued under B: refused, and the cache is not advanced.</summary>
    public void CrossAdapterContinuation_IsRefused()
    {
        using var kv = newKv();
        Run(kv, Prompt, 0, fx.A);
        Assert.Equal(Prompt.Length, kv.CurrentLength);
        AssertRefused(Record.Exception(() => Run(kv, [5], Prompt.Length, fx.B)), "another LoRA adapter", "this LoRA adapter");
        Assert.Equal(Prompt.Length, kv.CurrentLength);   // refused before any state changed
        Run(kv, [5], Prompt.Length, fx.A);               // the owner still continues it
        Assert.Equal(Prompt.Length + 1, kv.CurrentLength);
    }

    /// <summary>A prefilled under A, continued under the base model: refused.</summary>
    public void BaseAfterAdapter_IsRefused()
    {
        using var kv = newKv();
        Run(kv, Prompt, 0, fx.A);
        AssertRefused(Record.Exception(() => Run(kv, [5], Prompt.Length, null)), "another LoRA adapter", "the base model");
        Assert.Equal(Prompt.Length, kv.CurrentLength);
    }

    /// <summary>Prefilled by the base model, continued under A: refused.</summary>
    public void AdapterAfterBase_IsRefused()
    {
        using var kv = newKv();
        Run(kv, Prompt, 0, null);
        AssertRefused(Record.Exception(() => Run(kv, [5], Prompt.Length, fx.A)), "the base model", "this LoRA adapter");
        Assert.Equal(Prompt.Length, kv.CurrentLength);
    }

    /// <summary>The same adapter (and the base model) continues its own cache, prefill and several decode steps.</summary>
    public void SameOwnerContinuation_Works()
    {
        foreach (ILoraAdapter? owner in new ILoraAdapter?[] { fx.A, null })
        {
            using var kv = newKv();
            Run(kv, Prompt, 0, owner);
            for (int p = Prompt.Length; p < Prompt.Length + 3; p++) Run(kv, [5], p, owner);
            Assert.Equal(Prompt.Length + 3, kv.CurrentLength);
        }
    }

    /// <summary>Position 0 starts a new sequence: another owner rebinds the cache, and the old owner is then the intruder.</summary>
    public void RestartAtPositionZero_Rebinds()
    {
        using var kv = newKv();
        Run(kv, Prompt, 0, fx.A);
        Run(kv, Prompt, 0, fx.B);                         // new sequence under B
        Assert.Equal(Prompt.Length, kv.CurrentLength);
        Run(kv, [5], Prompt.Length, fx.B);                // B continues
        AssertRefused(Record.Exception(() => Run(kv, [6], Prompt.Length + 1, fx.A)), "another LoRA adapter", "this LoRA adapter");
        Run(kv, Prompt, 0, null);                         // and a base restart
        Run(kv, [5], Prompt.Length, null);
    }

    /// <summary>A zero-scale adapter runs the base forward, so it owns exactly what the base model owns (both directions).</summary>
    public void ZeroScaleAdapter_IsTheBaseModel()
    {
        using (var kv = newKv())
        {
            Run(kv, Prompt, 0, null);
            Run(kv, [5], Prompt.Length, fx.Zero);
            Run(kv, [6], Prompt.Length + 1, null);
            AssertRefused(Record.Exception(() => Run(kv, [7], Prompt.Length + 2, fx.A)), "the base model", "this LoRA adapter");
        }
        using (var kv = newKv())
        {
            Run(kv, Prompt, 0, fx.Zero);
            Run(kv, [5], Prompt.Length, null);
            AssertRefused(Record.Exception(() => Run(kv, [6], Prompt.Length + 1, fx.B)), "the base model", "this LoRA adapter");
        }
    }

    /// <summary>
    /// What the scheduler does: prefill then decode batches of two sequences with different owners never trip the guard, and a batch with ONE foreign
    /// continuation is refused whole (the valid request, listed first, is not advanced either).
    /// </summary>
    public void Batch_AdmitsWhole_AndSchedulerShapedBatchesPass()
    {
        using var kvBase = newKv();
        using var kvA = newKv();
        SequenceForwardRequest Req(IKvCache kv, int[] tokens, int first, ILoraAdapter? ad)
            => new() { TokenIds = tokens, Positions = Enumerable.Range(first, tokens.Length).ToArray(), KvCache = kv, Adapter = ad };
        void Batch(params SequenceForwardRequest[] rs) { foreach (var t in model.ForwardBatch(rs, -1)) t.Dispose(); }

        Batch(Req(kvBase, Prompt, 0, null), Req(kvA, Prompt, 0, fx.A));
        Assert.Equal(Prompt.Length, kvBase.CurrentLength);
        Assert.Equal(Prompt.Length, kvA.CurrentLength);
        for (int p = Prompt.Length; p < Prompt.Length + 2; p++)
            Batch(Req(kvBase, [5], p, null), Req(kvA, [5], p, fx.A));   // decode batches: same owners, no false trip
        Assert.Equal(Prompt.Length + 2, kvBase.CurrentLength);
        Assert.Equal(Prompt.Length + 2, kvA.CurrentLength);

        int next = Prompt.Length + 2;
        var ex = Record.Exception(() => Batch(Req(kvBase, [6], next, null), Req(kvA, [6], next, fx.B)));
        AssertRefused(ex, "another LoRA adapter", "this LoRA adapter");
        Assert.Equal(next, kvBase.CurrentLength);   // the valid first request did not run
        Assert.Equal(next, kvA.CurrentLength);

        // A refused batch records nothing: a restart (position 0, which REBINDS) listed before the foreign continuation must not have taken its cache from A.
        using var kvR = newKv();
        Run(kvR, Prompt, 0, fx.A);
        ex = Record.Exception(() => Batch(Req(kvR, Prompt, 0, fx.B), Req(kvA, [6], next, fx.B)));
        AssertRefused(ex, "another LoRA adapter", "this LoRA adapter");
        Run(kvR, [5], Prompt.Length, fx.A);   // still A's
    }

    /// <summary>A cache seeded from another carries that cache's owner (prefix snapshot restore), when the cache type can be seeded.</summary>
    public void SeededCache_CarriesTheOwner()
    {
        using var src = newKv();
        using var dst = newKv();
        Run(src, Prompt, 0, fx.A);
        if (dst is not IKvPrefixSeedable seedable || !seedable.TrySeedPrefixFrom(src, Prompt.Length)) return;   // not seedable here: nothing to carry
        Assert.Equal(Prompt.Length, dst.CurrentLength);
        AssertRefused(Record.Exception(() => Run(dst, [5], Prompt.Length, null)), "another LoRA adapter", "the base model");
        Run(dst, [5], Prompt.Length, fx.A);
    }

    /// <summary>The mutant: with the guard removed the cross-adapter and base-after-adapter continuations run (the blend the guard exists to stop).</summary>
    public void GuardRemoved_LetsTheBlendThrough()
    {
        setGuardDisabled(true);
        try
        {
            using var kv = newKv();
            Run(kv, Prompt, 0, fx.A);
            Assert.Null(Record.Exception(() => Run(kv, [5], Prompt.Length, fx.B)));
            Assert.Null(Record.Exception(() => Run(kv, [6], Prompt.Length + 1, null)));
        }
        finally { setGuardDisabled(false); }
    }
}
