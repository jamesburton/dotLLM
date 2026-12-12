using System.Globalization;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Tokenizers;
using Xunit;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// #2143 adapter lifetime in the engine: a request or a session that runs with a registry adapter holds a lease, so an unload while it runs defers the
/// disposal until the lease is released (exactly once), a request after the unload gets no adapter, and a disposed adapter throws wherever it is used
/// instead of letting a forward run as the base model. Determinism: "in flight" is a gate inside the stub model's forward, never a sleep (#2051).
/// Also #2143 item 5: a session's provenance tag must cover the adapter its forwards apply.
/// </summary>
public sealed class LoraAdapterLeaseTests
{
    private static readonly TimeSpan Wait = TimeSpan.FromMinutes(2);   // a hang guard only
    private static readonly InferenceOptions Opts = new() { Temperature = 0f, MaxTokens = 3 };
    private static readonly CacheProvenanceTag Tag = new("m", "t", "p", "a", "k");

    /// <summary>A LoRA adapter (real <see cref="LoraAdapter"/> underneath, no factors) that counts its disposals.</summary>
    private sealed class CountingAdapter(string name) : ILoraAdapter
    {
        private readonly LoraAdapter _inner = new(name, rank: 2, alpha: 2f, targetModules: ["q_proj"]);
        public int Disposals;
        public string Name => _inner.Name;
        public int Rank => _inner.Rank;
        public float Alpha => _inner.Alpha;
        public IReadOnlyList<string> TargetModules => _inner.TargetModules;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => _inner.GetLayerWeights(layerIndex, projName, region);
        public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights() => _inner.EnumerateWeights();
        public bool IsCompatible(ModelConfig baseConfig) => _inner.IsCompatible(baseConfig);
        public void Dispose() { Interlocked.Increment(ref Disposals); _inner.Dispose(); }
    }

    /// <summary>
    /// A dense stub model. When armed, its next adapter-carrying forward signals <see cref="Entered"/> and waits for <see cref="Gate"/>; every adapter forward
    /// then reads the adapter (as a real model reads its factors), which throws if the adapter was disposed under it.
    /// </summary>
    private sealed unsafe class GateModel : IModel
    {
        private int _armed;
        public readonly ManualResetEventSlim Entered = new(false);
        public readonly ManualResetEventSlim Gate = new(false);
        public int AdapterForwards;
        public void Arm() { Entered.Reset(); Gate.Reset(); Volatile.Write(ref _armed, 1); }
        public ModelConfig Config { get; } = new()
        {
            Architecture = DotLLM.Core.Configuration.Architecture.Llama, VocabSize = 16, HiddenSize = 8, NumLayers = 1, IntermediateSize = 8,
            NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 8, MaxSequenceLength = 64,
        };
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => Logits(t.Length, d);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => Logits(t.Length, d);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a) => WithAdapter(t.Length, d, a);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a, IMtpState? m) => WithAdapter(t.Length, d, a);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a, IMtpState? m, bool last) => WithAdapter(t.Length, d, a);

        private ITensor WithAdapter(int rows, int d, ILoraAdapter? a)
        {
            if (a is not null)
            {
                if (Interlocked.Exchange(ref _armed, 0) == 1)
                {
                    Entered.Set();
                    if (!Gate.Wait(Wait)) throw new TimeoutException("the test never opened the gate");
                }
                a.GetLayerWeights(0, "q_proj");   // a forward reads its adapter: a disposed one throws here
                AdapterForwards++;
            }
            return Logits(rows, d);
        }

        private ITensor Logits(int rows, int d)
        {
            int v = Config.VocabSize;
            nint ptr = (nint)NativeMemory.AlignedAlloc((nuint)(rows * v * sizeof(float)), 64);
            var span = new Span<float>((void*)ptr, rows * v);
            span.Fill(-10f);
            for (int r = 0; r < rows; r++) span[r * v + 3] = 10f;   // token 3, never EOS
            return new UnmanagedTensor(new TensorShape(rows, v), DType.Float32, d, ptr);
        }

        public void Dispose() { }
    }

    private sealed class CsvTokenizer : ITokenizer
    {
        public int VocabSize => 16;
        public int BosTokenId => 1;
        public int EosTokenId => 15;
        public int[] Encode(string text) => text.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        public string Decode(ReadOnlySpan<int> tokenIds) => string.Join(",", tokenIds.ToArray());
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => Decode(tokenIds);
        public string DecodeToken(int tokenId) => tokenId.ToString(CultureInfo.InvariantCulture);
        public int CountTokens(string text) => Encode(text).Length;
    }

    private static (TextGenerator Gen, GateModel Model) Build()
    {
        var model = new GateModel();
        return (new TextGenerator(model, new CsvTokenizer()), model);
    }

    [Fact]
    public async Task Unload_DuringAnInFlightForward_DefersTheDisposal_UntilTheRequestReleasesItsLease()
    {
        var (gen, model) = Build();
        var adapter = new CountingAdapter("a");
        using var registry = new LoraAdapterRegistry((_, _) => adapter);
        registry.Load("a", "p");

        model.Arm();
        var request = Task.Run(() =>
        {
            using var lease = registry.Acquire("a") ?? throw new InvalidOperationException("no lease");   // what the server route does
            return gen.Generate("2,4,6", Opts, adapter: lease.Adapter);
        });
        try
        {
            Assert.True(model.Entered.Wait(Wait), "the request never reached the forward");

            registry.Unload("a");                                      // DELETE /v1/lora/a while the forward runs
            Assert.Equal(0, adapter.Disposals);
            Assert.Null(registry.Acquire("a"));                        // a request after the unload gets no adapter
        }
        finally { model.Gate.Set(); }                                  // a failed assertion must not leave the request blocked
        var response = await request;                                  // every later forward of the request read the adapter without a throw
        Assert.NotEmpty(response.GeneratedTokenIds);
        Assert.True(model.AdapterForwards >= 2);                       // the prefill and at least one decode ran with it
        Assert.Equal(1, adapter.Disposals);                            // the request's lease was the last
        registry.Dispose();
        Assert.Equal(1, adapter.Disposals);                            // exactly once
    }

    [Fact]
    public void ADisposedAdapter_ThrowsOnTheNextForward_InsteadOfRunningTheBaseModel()
    {
        // The silent fallback this replaces: a disposed LoraAdapter cleared its weight table, GetLayerWeights answered null and every forward ran as the base model.
        var (gen, _) = Build();
        var adapter = new CountingAdapter("a");
        gen.Generate("2,4,6", Opts, adapter: adapter);                 // control: it runs while alive
        adapter.Dispose();

        Assert.Throws<ObjectDisposedException>(() => gen.Generate("2,4,6", Opts, adapter: adapter));
        var raw = new LoraAdapter("raw", 2, 2f, ["q_proj"]);
        raw.Dispose();
        Assert.Throws<ObjectDisposedException>(() => raw.GetLayerWeights(0, "q_proj"));
        Assert.Throws<ObjectDisposedException>(() => raw.EnumerateWeights());
        Assert.Throws<ObjectDisposedException>(() => raw.IsCompatible(new GateModel().Config));
        Assert.True(raw.IsDisposed);
    }

    [Fact]
    public async Task ASession_HoldsItsLease_UntilItIsDisposed()
    {
        var (gen, model) = Build();
        var adapter = new CountingAdapter("a");
        using var registry = new LoraAdapterRegistry((_, _) => adapter);
        registry.Load("a", "p");
        var lease = registry.Acquire("a")!;

        await using (var session = gen.CreateSession(Opts, Tag.WithLora(adapter), lease))
        {
            await session.PrefillAsync(new int[] { 2, 4, 6 });
            registry.Unload("a");                                      // unloaded while the session is open
            Assert.Equal(0, adapter.Disposals);
            await session.GenerateUntilBoundaryAsync(new DotLLM.Engine.Samplers.StopConditions.MaxTokensStopCondition(2));   // still applies it
            Assert.Same(adapter, session.Adapter);
        }
        Assert.Equal(1, adapter.Disposals);                            // the session released its lease, the last one
        Assert.True(lease.IsReleased);
        Assert.True(model.AdapterForwards >= 2);
    }

    [Fact]
    public void ASessionThatFailsToOpen_LeavesTheLeaseWithTheCaller()
    {
        var (gen, _) = Build();
        var adapter = new CountingAdapter("a");
        using var registry = new LoraAdapterRegistry((_, _) => adapter);
        registry.Load("a", "p");
        using var lease = registry.Acquire("a")!;

        Assert.Throws<ArgumentException>(() => gen.CreateSession(Opts, Tag, lease));   // the tag does not cover the adapter
        Assert.False(lease.IsReleased);
        Assert.Equal(1, registry.LeaseCount("a"));
    }

    // ── #2143 item 5: the provenance tag must cover the session's adapter ──

    [Fact]
    public async Task CreateSession_RefusesATag_ThatDoesNotCoverTheAdapterItsForwardsApply()
    {
        var (gen, _) = Build();
        var adapter = new CountingAdapter("a");
        var other = new LoraAdapter("other", 4, 2f, ["q_proj"]);       // different content (rank), so a different digest

        var ex = Assert.Throws<ArgumentException>(() => gen.CreateSession(Opts, Tag, adapter: adapter));   // a base-model tag for adapter state
        Assert.Contains("does not cover", ex.Message);
        Assert.Throws<ArgumentException>(() => gen.CreateSession(Opts, Tag.WithLora(other), adapter: adapter));   // another adapter's tag
        Assert.Throws<ArgumentException>(() => gen.CreateSession(Opts, Tag.WithLora(adapter)));              // an adapter tag for base state

        // The controls (so the refusals above can be told from a session that cannot open at all): the covering tags open.
        await using (gen.CreateSession(Opts, Tag.WithLora(adapter), adapter: adapter)) { }
        await using (gen.CreateSession(Opts, Tag)) { }
        Assert.Equal(new[] { nameof(CacheProvenanceTag.LoraDigest) }, Tag.Diff(Tag.WithLora(adapter)));
    }

    [Fact]
    public async Task CreateSession_OnAVariant_NeedsATagCoveringTheVariantsOwnAdapter()
    {
        var (gen, _) = Build();
        var own = new CountingAdapter("variant");
        gen.DefaultAdapter = own;

        Assert.Throws<ArgumentException>(() => gen.CreateSession(Opts, Tag));   // the session applies the variant's adapter: a base tag does not cover it
        await using var session = gen.CreateSession(Opts, Tag.WithLora(own));
        Assert.Same(own, session.Adapter);
    }
}
