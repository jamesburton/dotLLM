using System.Globalization;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Scheduler;
using DotLLM.Models.Architectures;
using DotLLM.Tokenizers;
using Xunit;
using Xunit.Abstractions;
using Fixture = DotLLM.Tests.Unit.Vulkan.VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// #2531 / #2539 review: <see cref="ContinuousBatchScheduler"/> never calls <see cref="IModel.ResetSequenceState"/>. On a recurrent host
/// WITHOUT threaded state (served one sequence at a time: the CUDA dense and MoE hybrids, CUDA LFM2/LFM3, the split hybrid) the host's own
/// position-0 reset is therefore the only thing that separates one scheduler sequence from the next, and a scheduler forward always
/// carries a KV cache. Under the old predicate (<c>kvCache is null</c>) the second request inherited the first one's GDN + conv state.
/// <para>The host here is the real CPU <see cref="Qwen3HybridDenseTransformerModel"/> (its forward, its predicate) behind a wrapper that
/// hides its threaded-state support, which is how those GPU hosts look to the scheduler. The observable is every logit the scheduler
/// was given, bit for bit, not the sampled tokens: an 8-token vocabulary's arg-max can survive a wrong state.</para>
/// </summary>
public sealed class ContinuousBatchSchedulerNonThreadedRecurrentResetTests(ITestOutputHelper output)
{
    private const int Vocab = 8, KvHeads = 2, HeadDim = 64;
    private static readonly int[] First = [1, 5, 2, 7, 3, 0], Second = [2, 6, 1, 4];

    [Fact]
    public async Task SecondRequest_OnANonThreadedRecurrentHost_StartsFromZeroRecurrentState()
    {
        using var fx = Fixture.Build(1717, QuantizationType.Q4_1);
        NonThreadedHost Host() => new(Qwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(
            fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.Q4_1, Vocab, fx.DenseConfig.HiddenSize));
        var opts = new InferenceOptions { Temperature = 0f, MaxTokens = 3 };

        using var cold = Host();
        using (var scheduler = NewScheduler(cold)) await RunOne(scheduler, Second, opts);

        using var used = Host();
        using var usedScheduler = NewScheduler(used);
        await RunOne(usedScheduler, First, opts);
        int firstForwards = used.Logits.Count;
        await RunOne(usedScheduler, Second, opts);

        Assert.Equal(0, used.ExplicitResets);   // the premise: the scheduler leaves the reset to the host
        Assert.All(used.Cached, Assert.True);   // ...and every forward it makes carries a KV cache
        var got = used.Logits.Skip(firstForwards).ToArray();
        Assert.Equal(cold.Logits.Count, got.Length);
        for (int f = 0; f < got.Length; f++)
            Assert.True(cold.Logits[f].AsSpan().SequenceEqual(got[f]),
                $"forward {f} of the second request differs from a cold run (max |diff| {MaxDiff(cold.Logits[f], got[f]):G4}): " +
                "it inherited the previous scheduler sequence's recurrent state.");

        // Sensitivity: the first request must leave a state that matters, or the comparison above could not fail. The second prompt's
        // prefill on top of the first sequence's final state (a continuation above 0, which never resets) is far from the cold one.
        using var probe = Host();
        using var kv = new SimpleKvCache(probe.AttentionLayerCount, KvHeads, HeadDim, 32);
        probe.Forward(First, Enumerable.Range(0, First.Length).ToArray(), -1, kv).Dispose();
        probe.Forward(Second, Enumerable.Range(First.Length, Second.Length).ToArray(), -1, kv, lastTokenLogitsOnly: cold.Logits[0].Length == Vocab).Dispose();
        double effect = MaxDiff(cold.Logits[0], probe.Logits[^1]);
        output.WriteLine($"carried-state effect on the second prompt's prefill logits: {effect:G4}");
        Assert.True(effect > 0.1, $"(measured 0.32) fixture cannot distinguish a carried state from a zero one: {effect:G4}");
    }

    private static double MaxDiff(float[] a, float[] b)
    {
        if (a.Length != b.Length) return double.PositiveInfinity;
        double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m;
    }

    private static ContinuousBatchScheduler NewScheduler(NonThreadedHost model)
        => new(model, new CsvTokenizer(), (_, size) => new SimpleKvCache(model.AttentionLayerCount, KvHeads, HeadDim, size));

    private static async Task<InferenceResponse> RunOne(ContinuousBatchScheduler scheduler, int[] prompt, InferenceOptions opts)
    {
        var handle = scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = opts });
        for (int i = 0; i < 500 && !scheduler.IsIdle; i++) scheduler.Step();
        Assert.True(scheduler.IsIdle);
        return await handle.Completion.ConfigureAwait(false);
    }

    private sealed class CsvTokenizer : ITokenizer
    {
        public int VocabSize => Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => Vocab - 1;
        public int[] Encode(string text)
            => text.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        public string Decode(ReadOnlySpan<int> tokenIds) => string.Join(",", tokenIds.ToArray());
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => Decode(tokenIds);
        public string DecodeToken(int tokenId) => tokenId.ToString(CultureInfo.InvariantCulture);
        public int CountTokens(string text) => Encode(text).Length;
    }

    /// <summary>
    /// The real CPU dense hybrid seen as a recurrent host with one model-owned state and no threading (every interface default the
    /// wrapper does not forward says "unsupported", which is what such a host reports). Records each forward's logits.
    /// </summary>
    private sealed class NonThreadedHost(Qwen3HybridDenseTransformerModel inner) : IModel
    {
        public List<float[]> Logits { get; } = [];
        public List<bool> Cached { get; } = [];
        public int ExplicitResets { get; private set; }
        public int AttentionLayerCount => inner.AttentionLayerCount;

        public ModelConfig Config => inner.Config;
        public long ComputeMemoryBytes => inner.ComputeMemoryBytes;
        public void Dispose() => inner.Dispose();
        public bool RequiresPerSequenceState => true;
        public void ResetSequenceState() { ExplicitResets++; inner.ResetSequenceState(); }

        private unsafe ITensor Record(ITensor t, IKvCache? kv)
        {
            Logits.Add(new ReadOnlySpan<float>((float*)t.DataPointer, (int)t.Shape.ElementCount).ToArray());
            Cached.Add(kv is not null);
            return t;
        }

        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => Record(inner.Forward(t, p, d), null);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => Record(inner.Forward(t, p, d, kv), kv);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, bool lastTokenLogitsOnly)
            => Record(((IModel)inner).Forward(t, p, d, kv, lastTokenLogitsOnly), kv);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a) => Forward(t, p, d, kv);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a, IMtpState? m) => Forward(t, p, d, kv);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a, IMtpState? m, bool last)
            => Forward(t, p, d, kv, last);
    }
}
