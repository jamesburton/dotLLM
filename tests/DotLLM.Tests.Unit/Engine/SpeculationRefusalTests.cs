using System.Globalization;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Server;
using DotLLM.Tokenizers;
using Xunit;
using TinyQwen = DotLLM.Tests.Unit.Engine.PrefixCacheFailedRequestTests.TinyQwen;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// Issue #2030 review: speculation rolls rejected drafts back by cutting the KV length. Where that is not enough, greedy output silently
/// differs from plain decode, so neither draft models nor prompt lookup may engage. An adapter request speculates only on a target that claims
/// <see cref="IModel.SupportsSpeculativeVerifyWithAdapter"/> (#2143; identity under an adapter that changes the output is
/// <c>AdapterSpeculationIdentityTests</c>). Each case pairs the refusal with a control arm that does speculate, so a test cannot pass because
/// nothing ever drafts.
/// </summary>
public sealed class SpeculationRefusalTests : IClassFixture<TinyQwen>
{
    private readonly TinyQwen _tiny;

    public SpeculationRefusalTests(TinyQwen tiny) => _tiny = tiny;

    private const string Prompt = "5,11,23,7,5,11,23,7,5,11,23,7";

    private static InferenceOptions Opts() => new() { Temperature = 0f, MaxTokens = 24 };

    /// <summary>The real model, optionally claiming recurrent state that cannot be checkpointed.</summary>
    /// <summary>Counts the recurrent checkpoints handed out and those disposed (a GPU host pools them; an undisposed one leaks device memory).</summary>
    private sealed class CheckpointTracker
    {
        public int Created, Disposed;

        public object New()
        {
            Created++;
            return new Token(this);
        }

        private sealed class Token(CheckpointTracker owner) : IDisposable
        {
            private bool _done;

            public void Dispose()
            {
                if (_done) return;
                _done = true;
                owner.Disposed++;
            }
        }
    }

    private sealed class Wrapped(IModel inner, bool recurrent = false, bool checkpoint = false, bool adapterVerify = false,
        CheckpointTracker? tracker = null, bool throwInVerify = false, string? declared = null) : IModel
    {
        public string? SpeculationBlocker => declared;
        public ModelConfig Config => inner.Config;
        public long ComputeMemoryBytes => 0;
        public bool RequiresPerSequenceState => recurrent;
        public bool SupportsRecurrentStateCheckpoint => checkpoint;
        public bool SupportsRuntimeLora => true;   // it forwards to the real model, which applies adapters
        public bool SupportsSpeculativeVerifyWithAdapter => adapterVerify;
        public void ResetSequenceState() { }
        public object CheckpointRecurrentState() => tracker?.New() ?? new object();
        public void RestoreRecurrentState(object? checkpoint) { }
        // A multi-row forward once a checkpoint exists is the verify forward (the prefill precedes the first checkpoint).
        private void MaybeThrow(int rows)
        {
            if (throwInVerify && rows > 1 && tracker is { Created: > 0 }) throw new InvalidOperationException("injected verify failure");
        }
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        { MaybeThrow(tokenIds.Length); return inner.Forward(tokenIds, positions, deviceId); }
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        { MaybeThrow(tokenIds.Length); return inner.Forward(tokenIds, positions, deviceId, kvCache); }
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        { MaybeThrow(tokenIds.Length); return inner.Forward(tokenIds, positions, deviceId, kvCache, adapter); }
        public void Dispose() { }
    }

    /// <summary>A context-gated drafter host (the Vulkan Inkling 2 DSpark shape): SupportsMtp stays false until PrepareMtpFor attaches the drafter.</summary>
    private sealed class Gated(IModel inner, bool hasDrafter) : IModel, IContextGatedMtp
    {
        public int Prepared;
        public ModelConfig Config => inner.Config;
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public bool HasMtpDrafter => hasDrafter;
        public bool PrepareMtpFor(int contextTokens) { Prepared++; return false; }
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
            => inner.Forward(tokenIds, positions, deviceId);
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
            => inner.Forward(tokenIds, positions, deviceId, kvCache);
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
            => inner.Forward(tokenIds, positions, deviceId, kvCache, adapter);
        public void Dispose() { }
    }

    /// <summary>An adapter that adapts nothing: what matters here is that one is attached to the request.</summary>
    private sealed class EmptyAdapter : ILoraAdapter
    {
        public string Name => "empty";
        public int Rank => 1;
        public float Alpha => 1f;
        public IReadOnlyList<string> TargetModules => [];
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public void Dispose() { }
    }

    private int Drafted(IModel target, IModel draft, bool lookup, Func<ModelConfig, int, IKvCache>? kv = null, ILoraAdapter? adapter = null)
    {
        var generator = lookup
            ? new TextGenerator(target, new IdsTokenizer(), kv, promptLookup: PromptLookupOptions.Create(3, 1))
            : new TextGenerator(target, new IdsTokenizer(), kv, draftModel: draft, draftKvCacheFactory: kv, speculativeCandidates: 3);
        var response = generator.Generate(Prompt, Opts(), adapter: adapter);
        return response.Timings.SpeculativeDraftTokens;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RecurrentTargetWithoutCheckpoint_DoesNotSpeculate(bool lookup)
    {
        Assert.True(Drafted(new Wrapped(_tiny.Model), _tiny.Model, lookup) > 0, "control arm drafted nothing");
        Assert.True(Drafted(new Wrapped(_tiny.Model, recurrent: true, checkpoint: true), _tiny.Model, lookup) > 0,
            "a checkpointing recurrent target must keep speculating");
        Assert.Equal(0, Drafted(new Wrapped(_tiny.Model, recurrent: true), _tiny.Model, lookup));
    }

    [Fact]
    public async Task Streaming_RefusesTheSameWay()
    {
        async Task<int> Streamed(IModel target, ILoraAdapter? adapter = null)
        {
            var generator = new TextGenerator(target, new IdsTokenizer(), draftModel: _tiny.Model, speculativeCandidates: 3);
            int drafted = 0;
            await foreach (var t in generator.GenerateStreamingTokensAsync(Prompt, Opts(), default, adapter))
                if (t.Timings is { } timings) drafted = timings.SpeculativeDraftTokens;
            return drafted;
        }

        using var emptyAdapter = new EmptyAdapter();
        Assert.True(await Streamed(new Wrapped(_tiny.Model)) > 0, "control arm drafted nothing");
        Assert.Equal(0, await Streamed(new Wrapped(_tiny.Model, recurrent: true)));
        Assert.Equal(0, await Streamed(new Wrapped(_tiny.Model), emptyAdapter));
        Assert.True(await Streamed(new Wrapped(_tiny.Model, adapterVerify: true), emptyAdapter) > 0,
            "a target that claims adapter-carrying verify forwards speculates under an adapter (#2143)");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void WindowedQuantizedKv_DoesNotSpeculate(bool lookup)
    {
        var model = _tiny.Model32;
        Func<ModelConfig, int, IKvCache> Kv(int window) => (cfg, size) => new QuantizedKvCache(
            KvGeometry.FromConfig(cfg, false), size, KvCacheDType.Q8_0, KvCacheDType.Q8_0, window);

        Assert.True(Drafted(model, model, lookup, Kv(0)) > 0, "control arm drafted nothing");
        Assert.Equal(0, Drafted(model, model, lookup, Kv(8)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LoraRequest_SpeculatesOnlyOnATargetThatClaimsAdapterVerify(bool lookup)
    {
        var target = new Wrapped(_tiny.Model);
        Assert.True(Drafted(target, _tiny.Model, lookup) > 0, "control arm drafted nothing");
        using var adapter = new EmptyAdapter();
        Assert.Equal(0, Drafted(target, _tiny.Model, lookup, adapter: adapter));
        Assert.True(Drafted(new Wrapped(_tiny.Model, adapterVerify: true), _tiny.Model, lookup, adapter: adapter) > 0,
            "a target that claims adapter-carrying verify forwards speculates under an adapter (#2143)");
    }

    /// <summary>
    /// Every recurrent checkpoint a draft-model or prompt-lookup round takes is disposed, rejected or not (#2143). The CUDA hybrid pools them and
    /// an undisposed one held device memory until a finalizer freed it, possibly after its context was gone and the address reused by another
    /// model: the CUDA runner saw the next test's model corrupted. The control requires that checkpoints were taken at all.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryRecurrentCheckpoint_IsDisposed(bool lookup)
    {
        var tracker = new CheckpointTracker();
        int drafted = Drafted(new Wrapped(_tiny.Model, recurrent: true, checkpoint: true, tracker: tracker), _tiny.Model, lookup);
        Assert.True(drafted > 0, "nothing was drafted");
        Assert.True(tracker.Created > 0, "no checkpoint was taken: the check could not fail");
        Assert.Equal(tracker.Created, tracker.Disposed);
    }

    /// <summary>
    /// A verify forward that throws still releases the checkpoint taken for the round (#2143 review L2): the dispose sits in a finally, so
    /// the exception path must not leak a pooled device checkpoint. The control requires the checkpoint to exist when the forward throws.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ThrowingVerifyForward_StillReleasesTheCheckpoint(bool lookup)
    {
        var tracker = new CheckpointTracker();
        var target = new Wrapped(_tiny.Model, recurrent: true, checkpoint: true, tracker: tracker, throwInVerify: true);
        var ex = Assert.ThrowsAny<Exception>(() => Drafted(target, _tiny.Model, lookup));
        Assert.Contains("injected verify failure", ex.ToString());
        Assert.True(tracker.Created > 0, "no checkpoint was taken before the throw: the check could not fail");
        Assert.Equal(tracker.Created, tracker.Disposed);
    }

    /// <summary>
    /// #2143 review L3: a context-gated drafter (SupportsMtp false until PrepareMtpFor) under an adapter on a model that does not claim
    /// SupportsMtpWithAdapter must say, by model name, that it decodes plain: never silently. Controls: the same request without an adapter reaches
    /// PrepareMtpFor (nothing is logged); a gated model with no drafter configured stays quiet under an adapter.
    /// </summary>
    [Fact]
    public void ContextGatedDrafter_UnderAnAdapter_IsRefusedByName_NotSilently()
    {
        using var adapter = new EmptyAdapter();
        string Run(Gated model, ILoraAdapter? a)
        {
            var err = new StringWriter();
            var old = Console.Error;
            Console.SetError(err);
            try { new TextGenerator(model, new IdsTokenizer(), mtpEnabled: true).Generate(Prompt, Opts(), adapter: a); }
            finally { Console.SetError(old); }
            return err.ToString();
        }

        var withDrafter = new Gated(_tiny.Model, hasDrafter: true);
        string log = Run(withDrafter, adapter);
        Assert.Contains("MTP ignored under a LoRA adapter", log);
        Assert.Contains(nameof(Gated), log);
        Assert.Equal(0, withDrafter.Prepared);   // the drafter was never attached for this request

        var control = new Gated(_tiny.Model, hasDrafter: true);
        Assert.DoesNotContain("MTP ignored", Run(control, null));
        Assert.True(control.Prepared > 0, "control: without an adapter the gate is consulted");

        Assert.DoesNotContain("MTP ignored", Run(new Gated(_tiny.Model, hasDrafter: false), adapter));
    }

    // #2085: a model that says it cannot speculate (dense CUDA) must not, even though it returns every verify row.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TargetThatDeclaresABlocker_DoesNotSpeculate(bool lookup)
    {
        Assert.True(Drafted(new Wrapped(_tiny.Model), _tiny.Model, lookup) > 0, "control arm drafted nothing");
        Assert.Equal(0, Drafted(new Wrapped(_tiny.Model, declared: "its verify rows differ from decode"), _tiny.Model, lookup));
    }

    [Fact]
    public void DraftLoader_LoadsNothingForATargetThatDeclaresABlocker_AndSaysWhy()
    {
        var warnings = new List<string>();
        var result = DraftModelLoader.LoadWith(new Wrapped(_tiny.Model, declared: "its verify rows differ from decode"), "cpu",
            _tiny.Config, speculativeCandidates: 3, warnings.Add, _ => throw new InvalidOperationException("must not load"));

        Assert.Null(result);
        Assert.Contains("its verify rows differ from decode", Assert.Single(warnings));
    }

    [Fact]
    public void DraftLoader_LoadsNothingForARecurrentTargetWithoutCheckpoint()
    {
        var warnings = new List<string>();
        var result = DraftModelLoader.LoadWith(new Wrapped(_tiny.Model, recurrent: true), "cpu", _tiny.Config,
            speculativeCandidates: 3, warnings.Add, _ => throw new InvalidOperationException("must not load"));

        Assert.Null(result);
        Assert.Contains("draft model not loaded", Assert.Single(warnings));
    }

    private sealed class IdsTokenizer : ITokenizer
    {
        public int VocabSize => TinyQwen.Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int[] Encode(string text) => text.Split(',').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
        public int CountTokens(string text) => Encode(text).Length;
        public string Decode(ReadOnlySpan<int> ids) => string.Join(",", ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool stripBosSpace) => Decode(ids);
        public string DecodeToken(int id) => id.ToString(CultureInfo.InvariantCulture);
    }
}
