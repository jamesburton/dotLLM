using System.Globalization;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Scheduler;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Lfm2Moe;
using DotLLM.Tokenizers;
using Xunit;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Engine.Scheduler;

/// <summary>
/// Adapter requests on the continuous-batch scheduler (#2143). They used to bypass it (the batch forward carried no adapter). Now each sequence carries its adapter on
/// every forward, a mixed batch is grouped by adapter, and an adapter sequence never reads or writes a prefix cache. Real CPU model with threaded recurrent state (the tiny
/// synthetic LFM2-MoE, which applies adapters in <c>ForwardBatch</c> and takes recurrent prefix snapshots), so the references are the same model's own single-request runs.
/// </summary>
public sealed class ContinuousBatchSchedulerLoraTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-sched-lora-").FullName;
    private readonly List<IDisposable> _owned = [];
    private static readonly Func<ModelConfig, int, IKvCache> Kvf = (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size);

    public void Dispose()
    {
        foreach (var d in _owned) d.Dispose();
        try { Directory.Delete(_dir, true); } catch { /* best-effort */ }
    }

    private Lfm2MoeTransformerModel NewModel(string name)
    {
        string path = Path.Combine(_dir, name + ".gguf");
        File.WriteAllBytes(path, Lfm2LoraTests.Build());
        var gguf = GgufFile.Open(path);
        var m = Lfm2MoeTransformerModel.LoadFromGguf(gguf, Lfm2LoraTests.Config);
        _owned.Insert(0, gguf); _owned.Insert(0, m);
        return m;
    }

    private (int Layer, int In, int Out) Dims(string site) => site switch
    {
        "in_proj" => (0, 32, 96), "out_proj" => (0, 32, 32),
        "q_proj" => (1, 32, 32), "k_proj" => (1, 32, 16), "v_proj" => (1, 32, 16), "o_proj" => (1, 32, 32),
        "gate_proj" => (0, 32, 64), "up_proj" => (0, 32, 64), "down_proj" => (0, 64, 32),
        _ => throw new ArgumentException(site),
    };

    /// <summary>An adapter over the given sites with factor values keyed by <paramref name="seed"/>, strong enough to change greedy decoding of the tiny model.</summary>
    private unsafe LoraAdapter Adapter(int seed, params string[] sites)
    {
        var ad = new LoraAdapter("a" + seed, 3, 9f, sites);
        foreach (string site in sites)
        {
            var (layer, inDim, outDim) = Dims(site);
            nint a = LoraAdapter.AllocAligned(outDim * 3), b = LoraAdapter.AllocAligned(inDim * 3);
            for (int i = 0; i < outDim * 3; i++) ((float*)a)[i] = MathF.Sin(i * (seed + 1) + seed) * 0.5f;
            for (int i = 0; i < inDim * 3; i++) ((float*)b)[i] = MathF.Cos(i * (seed + 2) + seed) * 0.5f;
            ad.AddLayerWeights(layer, site, new LoraLayerWeights(a, b, inDim, outDim));
        }
        _owned.Add(ad);
        return ad;
    }

    private sealed class CsvTokenizer : ITokenizer
    {
        public int VocabSize => 48;
        public int BosTokenId => 1;
        public int EosTokenId => -1;   // never stop on EOS: every request generates its full max_tokens
        public int[] Encode(string text) => text.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        public string Decode(ReadOnlySpan<int> ids) => string.Join(",", ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool stripBosSpace) => Decode(ids);
        public string DecodeToken(int id) => id.ToString(CultureInfo.InvariantCulture);
        public int CountTokens(string text) => Encode(text).Length;
    }

    private static InferenceOptions Greedy(int max = 6, string? suffix = null) => new() { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = max, GenerationPromptSuffix = suffix };

    private static void Drive(ContinuousBatchScheduler s)
    {
        for (int i = 0; i < 2000 && !s.IsIdle; i++) s.Step();
        Assert.True(s.IsIdle);
    }

    private int[] Reference(string name, int[] prompt, ILoraAdapter? adapter, int max = 6)
    {
        var model = NewModel(name);
        var gen = new TextGenerator(model, new CsvTokenizer(), Kvf, mtpEnabled: false);
        return gen.Generate(string.Join(",", prompt), Greedy(max), adapter: adapter).GeneratedTokenIds;
    }

    /// <summary>
    /// Adapter A, adapter B and no adapter submitted together share batched forwards on ONE model: every response equals the single-request TextGenerator run of the same
    /// prompt with that adapter (no adapter reaches another sequence), the three outputs differ (so crossing them would show), and the batch really was shared.
    /// </summary>
    [Fact]
    public async Task MixedAdapterBatch_EachSequenceGetsItsOwnAdapter_AndMatchesTheSingleRequestRun()
    {
        var a = Adapter(1, "in_proj", "down_proj");
        var b = Adapter(2, "out_proj", "o_proj", "gate_proj");
        int[] prompt = [3, 9, 14, 21, 5, 30];
        int[] refA = Reference("ref-a", prompt, a), refB = Reference("ref-b", prompt, b), refNone = Reference("ref-n", prompt, null);
        Assert.NotEqual(refA, refNone); Assert.NotEqual(refB, refNone); Assert.NotEqual(refA, refB);

        var model = NewModel("sched");
        using var scheduler = new ContinuousBatchScheduler(model, new CsvTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        var hA = scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = Greedy(), Adapter = a });
        var hNone = scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = Greedy() });
        var hB = scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = Greedy(), Adapter = b });
        var hA2 = scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = Greedy(), Adapter = a });
        Drive(scheduler);

        Assert.Equal(refA, (await hA.Completion).GeneratedTokenIds);
        Assert.Equal(refNone, (await hNone.Completion).GeneratedTokenIds);
        Assert.Equal(refB, (await hB.Completion).GeneratedTokenIds);
        Assert.Equal(refA, (await hA2.Completion).GeneratedTokenIds);
    }

    /// <summary>A mixed batch reaches the model as per-adapter groups (base first), each homogeneous and in order, and the results come back in submission order.</summary>
    [Fact]
    public unsafe void MixedBatch_IsPartitionedByAdapter_IntoHomogeneousForwardBatches_AndResultsKeepSubmissionOrder()
    {
        var a = Adapter(1, "in_proj");
        var b = Adapter(2, "out_proj");
        var stub = new BatchStub();
        using var scheduler = new ContinuousBatchScheduler(stub, new CsvTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        ILoraAdapter?[] order = [a, null, b, a, null];
        var batch = order.Select((ad, i) => new SequenceForwardRequest { TokenIds = new[] { i }, Positions = new[] { 0 }, KvCache = null!, Adapter = ad }).ToList();

        var results = scheduler.ForwardBatchByAdapter(batch);

        Assert.Equal(3, stub.Batches.Count);                                                            // base, A, B
        Assert.All(stub.Batches, g => Assert.Single(g.Select(r => r.Adapter).Distinct(ReferenceEqualityComparer.Instance)));
        Assert.Null(stub.Batches[0][0].Adapter);                                                        // base group first
        Assert.Equal(2, stub.Batches.Single(g => ReferenceEquals(g[0].Adapter, a)).Count);
        for (int i = 0; i < order.Length; i++)
            Assert.Equal((float)i, ((float*)results[i].DataPointer)[0]);                               // result i is request i's, whatever the grouping
        foreach (var r in results) r.Dispose();

        // A homogeneous batch is passed through whole, untouched.
        stub.Batches.Clear();
        foreach (var r in scheduler.ForwardBatchByAdapter(batch.Where(r => ReferenceEquals(r.Adapter, a)).ToList())) r.Dispose();
        Assert.Single(stub.Batches);
    }

    /// <summary>Grouping is by adapter INSTANCE, not name: two distinct adapters that share a name (a reload, a second registry) are different weights and must never share a forward batch.</summary>
    [Fact]
    public unsafe void MixedBatch_TwoDistinctAdaptersWithTheSameName_AreNeverFusedIntoOneGroup()
    {
        var a1 = Adapter(1, "in_proj");
        var a2 = Adapter(2, "in_proj");
        Assert.NotSame(a1, a2);
        var named = new NamedAdapter("same", a1);
        var named2 = new NamedAdapter("same", a2);
        Assert.Equal(named.Name, named2.Name);
        var stub = new BatchStub();
        using var scheduler = new ContinuousBatchScheduler(stub, new CsvTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        ILoraAdapter?[] order = [named, named2, named, named2];
        var batch = order.Select((ad, i) => new SequenceForwardRequest { TokenIds = new[] { i }, Positions = new[] { 0 }, KvCache = null!, Adapter = ad }).ToList();

        var results = scheduler.ForwardBatchByAdapter(batch);

        Assert.Equal(2, stub.Batches.Count);
        Assert.All(stub.Batches, g => Assert.Single(g.Select(r => r.Adapter).Distinct(ReferenceEqualityComparer.Instance)));
        for (int i = 0; i < order.Length; i++) Assert.Equal((float)i, ((float*)results[i].DataPointer)[0]);
        foreach (var r in results) r.Dispose();
    }

    /// <summary>A view of another adapter under a chosen name (the registry hands out one instance per name, so a test has to build the collision itself).</summary>
    private sealed class NamedAdapter(string name, ILoraAdapter inner) : ILoraAdapter
    {
        public string Name => name;
        public int Rank => inner.Rank;
        public float Alpha => inner.Alpha;
        public IReadOnlyList<string> TargetModules => inner.TargetModules;
        public bool IsCompatible(ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => inner.GetLayerWeights(layerIndex, projName, region);
        public void Dispose() { }
    }

    /// <summary>A model that records each ForwardBatch call and returns request <c>i</c>'s first token id as its (1 x 1) logits.</summary>
    private sealed unsafe class BatchStub : IModel
    {
        public List<List<SequenceForwardRequest>> Batches { get; } = [];
        public ModelConfig Config => new() { Architecture = DotLLM.Core.Configuration.Architecture.Llama, VocabSize = 4, NumLayers = 1, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 4, HiddenSize = 4, IntermediateSize = 4, MaxSequenceLength = 8 };
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => throw new NotSupportedException();
        public IReadOnlyList<DotLLM.Core.Tensors.ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
        {
            Batches.Add([.. requests]);
            var list = new List<DotLLM.Core.Tensors.ITensor>();
            foreach (var r in requests)
            {
                var t = DotLLM.Core.Tensors.UnmanagedTensor.Allocate(new DotLLM.Core.Tensors.TensorShape(1, 1), DotLLM.Core.Tensors.DType.Float32, -1);
                ((float*)t.DataPointer)[0] = r.TokenIds.Span[0];
                list.Add(t);
            }
            return list;
        }
        public void Dispose() { }
    }

    /// <summary>
    /// Prefix isolation (recurrent snapshots): a base turn files a snapshot; an adapter request over the same history does NOT restore it (cold) and files none, and a base
    /// request afterwards still hits. The adapter output equals a cold adapter run, so no base-conditioned state reached it.
    /// </summary>
    [Fact]
    public async Task AdapterRequests_NeverRestoreOrLeaveARecurrentPrefixSnapshot()
    {
        var a = Adapter(1, "in_proj", "down_proj");
        int[] g = [40, 41];
        int[] p1 = [.. Enumerable.Range(2, 24)];
        int[] turn1 = [.. p1, .. g];
        int[] turn2 = [.. p1, 30, 31, 32, 33, 34, .. g];
        int[] turn3 = [.. p1, 20, 21, 22, 23, 24, .. g];
        var opts = Greedy(4, "40,41");

        var model = NewModel("prefix");
        using var scheduler = new ContinuousBatchScheduler(model, new CsvTokenizer(), Kvf, new ContinuousBatchSchedulerOptions { RecurrentPrefixCacheEntries = 4 });
        async Task<InferenceResponse> Run(int[] prompt, ILoraAdapter? adapter)
        {
            var h = scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = opts, Adapter = adapter });
            Drive(scheduler);
            return await h.Completion;
        }

        await Run(turn1, null);
        Assert.True(scheduler.RecurrentPrefixEntryCount >= 1, "control: the base turn must file a snapshot");
        int entriesAfterBase = scheduler.RecurrentPrefixEntryCount;

        var control = await Run(turn2, null);
        Assert.True(control.Timings.CachedTokenCount > 0, "control: a base request over the shared history must hit");

        var adapterTurn = await Run(turn3, a);
        Assert.Equal(0, adapterTurn.Timings.CachedTokenCount);                                  // no restore under an adapter
        Assert.Equal(Reference("cold-a", turn3, a, 4), adapterTurn.GeneratedTokenIds);          // and the output is the cold adapter run
        Assert.Equal(entriesAfterBase, scheduler.RecurrentPrefixEntryCount);                    // and it filed nothing

        var again = await Run([.. p1, 11, 12, 13, .. g], null);
        Assert.True(again.Timings.CachedTokenCount > 0, "a base request after an adapter request must still hit");
    }

    /// <summary>
    /// A request whose adapter the model cannot apply (a wrong-shape site) fails ALONE: its completion faults with the model's refusal, a base request in the same
    /// batch still completes with the base output, and nothing of the bad adapter ran as the base model.
    /// </summary>
    [Fact]
    public async Task AnAdapterTheModelCannotApply_IsRefusedAtSubmit_AndNeverTouchesOtherRequests()
    {
        var model = NewModel("refuse");
        using var scheduler = new ContinuousBatchScheduler(model, new CsvTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        var ad = new LoraAdapter("bad", 3, 4f, ["in_proj"]);
        nint f = LoraAdapter.AllocAligned(64 * 3), g = LoraAdapter.AllocAligned(31 * 3);   // 31, not the model's 32, inputs
        ad.AddLayerWeights(0, "in_proj", new LoraLayerWeights(f, g, 31, 64));
        _owned.Add(ad);
        int[] prompt = [3, 9, 14, 21, 5, 30];
        int[] expected = Reference("refuse-ref", prompt, null);
        Assert.Throws<LoraNotSupportedException>(() => scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = Greedy(), Adapter = ad }));   // refused before it is queued
        var ok = scheduler.Submit(new InferenceRequest { TokenIds = prompt, Options = Greedy() });
        Drive(scheduler);
        Assert.Equal(expected, (await ok.Completion).GeneratedTokenIds);
    }
}
