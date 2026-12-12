using System.Globalization;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// A "base + adapter" variant's built-in <see cref="TextGenerator.DefaultAdapter"/> is leased like a registry adapter (#2143): a request holds it for its
/// whole run, so the model's unload (<see cref="TextGenerator.ReleaseDefaultAdapter"/>) racing it defers the disposal until the request's last forward
/// instead of failing that request mid-forward; a request that starts after the release is refused, never answered from the base model. Gated stub model.
/// </summary>
public sealed class TextGeneratorDefaultAdapterLeaseTests
{
    private const int Vocab = 16;

    [Fact]
    public async Task ReleaseDuringARequest_DefersTheDisposal_UntilTheRequestEnds()
    {
        var inner = new TrackingAdapter("v");
        var model = new GatedModel { GateOnForward = 1 };
        var gen = new TextGenerator(model, new CsvTokenizer(), (cfg, n) => new SimpleKvCache(KvGeometry.FromConfig(cfg), n), mtpEnabled: false)
        {
            DefaultAdapter = new ScaledLoraAdapter(inner, 1f),
        };
        var run = Task.Run(() => gen.Generate("1,2,3", new InferenceOptions { Temperature = 0f, MaxTokens = 3 }));
        Assert.True(model.Entered.Wait(TimeSpan.FromSeconds(30)), "the request never reached its decode forward");

        var release = Task.Run(gen.ReleaseDefaultAdapter);   // the model's unload, from another thread
        await release;
        Assert.Equal(0, inner.Disposals);                     // the request's hold keeps it alive

        model.Release.Set();
        var r = await run;
        Assert.Equal(3, r.GeneratedTokenCount);
        Assert.True(model.AdapterForwards >= 3, "the variant's adapter rode every forward");
        Assert.Equal(1, inner.Disposals);                     // released with the request's hold, exactly once
        Assert.Equal(0, model.UsedAfterDisposal);

        // After the release a request is refused (the variant is gone), never run as the base model.
        Assert.Throws<ObjectDisposedException>(() => gen.Generate("1,2,3", new InferenceOptions { Temperature = 0f, MaxTokens = 2 }));
        Assert.Equal(1, inner.Disposals);
    }

    [Fact]
    public void ReleaseWithNoRequest_DisposesAtOnce_AndNotifiesTheHolders()
    {
        var inner = new TrackingAdapter("v");
        var gen = new TextGenerator(new GatedModel(), new CsvTokenizer(), (cfg, n) => new SimpleKvCache(KvGeometry.FromConfig(cfg), n), mtpEnabled: false)
        {
            DefaultAdapter = new ScaledLoraAdapter(inner, 0.5f),
        };
        var inbox = new LoraReleaseInbox();
        var view = gen.DefaultAdapter!;
        inbox.Watch(view);                     // a model that staged the variant's (view) adapter
        gen.ReleaseDefaultAdapter();
        Assert.Equal(1, inner.Disposals);
        Assert.True(inbox.TryTake(out var posted));            // told on release, so its staged copy is freed
        Assert.Same(view, posted);                             // the object it watched (the view), not the inner
        gen.ReleaseDefaultAdapter();                            // idempotent
        Assert.Equal(1, inner.Disposals);
    }

    private sealed class TrackingAdapter(string name) : ILoraAdapter
    {
        private int _disposals;
        public int Disposals => Volatile.Read(ref _disposals);
        public string Name => name;
        public int Rank => 1;
        public float Alpha => 1f;
        public IReadOnlyList<string> TargetModules => ["q_proj"];
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public void Dispose() => Interlocked.Increment(ref _disposals);
    }

    private sealed unsafe class GatedModel : IModel
    {
        private int _forwards;
        public int GateOnForward { get; init; } = -1;
        public ManualResetEventSlim Entered { get; } = new();
        public ManualResetEventSlim Release { get; } = new();
        public int UsedAfterDisposal, AdapterForwards;
        public ModelConfig Config => new()
        {
            VocabSize = Vocab, NumLayers = 1, NumAttentionHeads = 1, NumKvHeads = 1, HiddenSize = 4, IntermediateSize = 8, HeadDim = 4,
            MaxSequenceLength = 64, Architecture = DotLLM.Core.Configuration.Architecture.Llama,
        };
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => Core(t.Length, null);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => Core(t.Length, null);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? adapter) => Core(t.Length, adapter);

        private ITensor Core(int rows, ILoraAdapter? adapter)
        {
            int n = Interlocked.Increment(ref _forwards) - 1;
            if (adapter is not null) Interlocked.Increment(ref AdapterForwards);
            if (n == GateOnForward)
            {
                Entered.Set();
                if (!Release.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException("test gate never opened");
            }
            if (adapter is not null && LoraAdapterLifetime.Unwrap(adapter) is TrackingAdapter { Disposals: > 0 }) Interlocked.Increment(ref UsedAfterDisposal);
            var logits = UnmanagedTensor.Allocate(new TensorShape(rows, Vocab), DType.Float32, -1);
            float* dst = (float*)logits.DataPointer;
            for (int i = 0; i < rows * Vocab; i++) dst[i] = (i % Vocab) == 5 ? 10f : -10f;
            return logits;
        }

        public void Dispose() { }
    }

    private sealed class CsvTokenizer : ITokenizer
    {
        public int VocabSize => Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int[] Encode(string text) => text.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        public string Decode(ReadOnlySpan<int> ids) => string.Join(",", ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool stripBosSpace) => Decode(ids);
        public string DecodeToken(int id) => id.ToString(CultureInfo.InvariantCulture);
        public int CountTokens(string text) => Encode(text).Length;
    }
}
