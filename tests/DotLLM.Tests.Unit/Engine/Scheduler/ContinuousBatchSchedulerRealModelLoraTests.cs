using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.PromptCache;
using DotLLM.Engine.Scheduler;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.Scheduler;

/// <summary>
/// Mixed-adapter scheduling on the server-reachable CPU path (#2143): a REAL <see cref="TransformerModel"/> (SmolLM-135M Q8_0 from the model cache), paged KV and the prefix trie,
/// the shape <c>dotllm serve</c> builds for a dense CPU model. A decorator records every <see cref="IModel.ForwardBatch"/> call so the test can say what the batch really was.
/// </summary>
public sealed class ContinuousBatchSchedulerRealModelLoraTests
{
    private static readonly string CachedSmolLmPath =
        TestFixtureResolver.ResolveFile([], "QuantFactory", "SmolLM-135M-GGUF", ["SmolLM-135M.Q8_0.gguf"], null).Path ?? string.Empty;

    /// <summary>Delegates to the real model and records the adapter composition of every batched forward.</summary>
    private sealed class RecordingModel(TransformerModel inner) : IModel
    {
        public List<ILoraAdapter?[]> Batches { get; } = [];
        public ModelConfig Config => inner.Config;
        public long ComputeMemoryBytes => inner.ComputeMemoryBytes;
        public bool SupportsRuntimeLora => inner.SupportsRuntimeLora;
        public void RequireAdapterAcceptable(ILoraAdapter adapter) => inner.RequireAdapterAcceptable(adapter);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => inner.Forward(t, p, d);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => inner.Forward(t, p, d, kv);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, bool last) => ((IModel)inner).Forward(t, p, d, kv, last);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a) => ((IModel)inner).Forward(t, p, d, kv, a);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a, IMtpState? mtp, bool last) => ((IModel)inner).Forward(t, p, d, kv, a, mtp, last);
        public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
        {
            Batches.Add(requests.Select(r => r.Adapter).ToArray());
            return inner.ForwardBatch(requests, deviceId);
        }
        public void Dispose() { }
    }

    private static unsafe LoraAdapter BuildAdapter(string name, ModelConfig cfg, int seed, float amp = 0.6f, int rank = 4, float alpha = 16f)
    {
        var rng = new Random(seed);
        int qOut = cfg.NumAttentionHeads * cfg.HeadDim, kvOut = cfg.NumKvHeads * cfg.HeadDim;
        var adapter = new LoraAdapter(name, rank, alpha, ["q_proj", "v_proj"]);
        for (int layer = 0; layer < cfg.NumLayers; layer++)
            foreach (var (proj, inDim, outDim) in new[] { ("q_proj", cfg.HiddenSize, qOut), ("v_proj", cfg.HiddenSize, kvOut) })
            {
                nint b = LoraAdapter.AllocAligned((long)inDim * rank), a = LoraAdapter.AllocAligned((long)rank * outDim);
                var bs = new Span<float>((void*)b, inDim * rank); var asp = new Span<float>((void*)a, rank * outDim);
                for (int i = 0; i < bs.Length; i++) bs[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
                for (int i = 0; i < asp.Length; i++) asp[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
                adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
            }
        return adapter;
    }

    private sealed class Rig : IDisposable
    {
        public GgufFile Gguf { get; }
        public TransformerModel Real { get; }
        public RecordingModel Model { get; }
        public DotLLM.Tokenizers.ITokenizer Tokenizer { get; }
        public PagedKvCacheFactory Paged { get; }
        public PrefixTrieManager Trie { get; }
        public ContinuousBatchScheduler Scheduler { get; }

        public Rig()
        {
            Gguf = GgufFile.Open(CachedSmolLmPath);
            var cfg = GgufModelConfigExtractor.Extract(Gguf.Metadata);
            Real = TransformerModel.LoadFromGguf(Gguf, cfg);
            Model = new RecordingModel(Real);
            Tokenizer = GgufBpeTokenizerFactory.Load(Gguf.Metadata);
            Paged = new PagedKvCacheFactory(cfg.NumLayers, cfg.NumKvHeads, cfg.HeadDim, 16, maxTotalTokens: 16 * 128);
            Trie = new PrefixTrieManager(Paged);
            Scheduler = new ContinuousBatchScheduler(Model, Tokenizer, (_, maxSeq) => Paged.Create(maxSeq), new ContinuousBatchSchedulerOptions(), pagedPool: Paged.Pool, prefixCache: Trie);
        }

        public ISchedulerRequest Submit(int[] prompt, ILoraAdapter? adapter, int maxTokens = 5)
            => Scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = new InferenceOptions { Temperature = 0f, MaxTokens = maxTokens }, Adapter = adapter });

        public void Drive()
        {
            for (int i = 0; i < 5000 && !Scheduler.IsIdle; i++) Scheduler.Step();
            Assert.True(Scheduler.IsIdle, "scheduler did not reach idle");
        }

        public void Dispose()
        {
            Scheduler.Dispose(); Trie.Dispose(); Paged.Dispose(); Model.Dispose(); Real.Dispose(); Gguf.Dispose();
        }
    }

    /// <summary>
    /// Adapter A, base, adapter B, A again and base again, submitted together: every output equals the same request run alone, the three differ (so a mix-up would show), the
    /// model really received SHARED batches (a batch of two A rows), and every batched forward the model saw was homogeneous in its adapter. The last two assertions are what
    /// fail with grouping disabled: the model's own batch loop happens to apply adapters per request correctly, so the outputs alone would not notice.
    /// </summary>
    [SkippableFact]
    public async Task MixedAdapters_OnARealTransformerModel_AreGroupedSharedAndEachEqualsItsSoloRun()
    {
        Skip.IfNot(File.Exists(CachedSmolLmPath), $"SmolLM-135M GGUF not cached at {CachedSmolLmPath}");
        using var rig = new Rig();
        var cfg = rig.Model.Config;
        using var a = BuildAdapter("A", cfg, 11);
        using var b = BuildAdapter("B", cfg, 29);
        int[] prompt = rig.Tokenizer.Encode("The quick brown fox jumps over the lazy dog and then");

        async Task<int[]> Solo(ILoraAdapter? ad)
        {
            var h = rig.Submit(prompt, ad);
            rig.Drive();
            return (await h.Completion).GeneratedTokenIds.ToArray();
        }
        int[] soloBase = await Solo(null), soloA = await Solo(a), soloB = await Solo(b);
        Assert.NotEqual(soloA, soloBase);
        Assert.NotEqual(soloB, soloBase);
        Assert.NotEqual(soloA, soloB);

        rig.Model.Batches.Clear();
        ILoraAdapter?[] order = [a, null, b, a, null];
        var handles = order.Select(ad => rig.Submit(prompt, ad)).ToArray();
        rig.Drive();
        var outs = new int[order.Length][];
        for (int i = 0; i < order.Length; i++) outs[i] = (await handles[i].Completion).GeneratedTokenIds.ToArray();

        Assert.Equal(soloA, outs[0]);
        Assert.Equal(soloBase, outs[1]);
        Assert.Equal(soloB, outs[2]);
        Assert.Equal(soloA, outs[3]);
        Assert.Equal(soloBase, outs[4]);

        Assert.NotEmpty(rig.Model.Batches);
        Assert.All(rig.Model.Batches, batch => Assert.Single(batch.Distinct(ReferenceEqualityComparer.Instance)));   // never a mixed batch to the model
        Assert.Contains(rig.Model.Batches, batch => batch.Length == 2 && ReferenceEquals(batch[0], a));              // the two A rows really shared one forward
        Assert.Contains(rig.Model.Batches, batch => batch.Length == 2 && batch[0] is null);                            // and the two base rows another
    }

    /// <summary>
    /// The prefix trie on the same real path: a base request files the prompt, a later base request over it hits, and an adapter request over the same prompt reads nothing
    /// (it prefills in full) and files nothing (a base request afterwards still hits exactly the base entry).
    /// </summary>
    [SkippableFact]
    public async Task AdapterRequests_OnARealTransformerModel_NeverTouchThePrefixTrie()
    {
        Skip.IfNot(File.Exists(CachedSmolLmPath), $"SmolLM-135M GGUF not cached at {CachedSmolLmPath}");
        using var rig = new Rig();
        using var a = BuildAdapter("A", rig.Model.Config, 11);
        int[] prompt = rig.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog and then the dog wakes up. ", 4)));
        Assert.True(prompt.Length >= 32, "the prompt must span whole KV blocks for the trie to hold it");

        async Task Run(ILoraAdapter? ad) { var h = rig.Submit(prompt, ad, 2); rig.Drive(); await h.Completion; }

        await Run(null);
        long cachedAfterFirst = rig.Scheduler.CachedPromptTokens;
        Assert.Equal(0, cachedAfterFirst);
        await Run(null);
        long cachedAfterBase = rig.Scheduler.CachedPromptTokens;
        Assert.True(cachedAfterBase > 0, "a second base request must hit the trie");

        long prefilledBefore = rig.Scheduler.PrefilledPromptTokens;
        await Run(a);
        Assert.Equal(cachedAfterBase, rig.Scheduler.CachedPromptTokens);                      // the adapter request was served nothing
        Assert.Equal(prefilledBefore + prompt.Length, rig.Scheduler.PrefilledPromptTokens);   // and prefilled the whole prompt itself

        await Run(null);
        Assert.Equal(cachedAfterBase * 2, rig.Scheduler.CachedPromptTokens);                  // the base entry is intact: the same hit as before
    }
}
