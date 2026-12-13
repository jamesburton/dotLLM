using System.Globalization;
using System.Net.Http.Headers;
using System.Runtime.InteropServices;
using System.Text;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using System.Collections.Concurrent;
using DotLLM.Core.Models;
using DotLLM.HuggingFace;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Server;
using DotLLM.Server.Endpoints;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// <summary>
/// Issue #2116: a chat / completion / messages / ollama request that was admitted for model X must run on X's scheduler, never on the
/// scheduler of a model a concurrent request swapped in between admission and enqueue. No real model: two stub models behind real
/// <see cref="ContinuousBatchSchedulerService"/>s, a request-handling thread that performs the swap deterministically (the first time
/// the request touches the model's tokenizer or chat template, i.e. after admission and before the scheduler is read), and a count of
/// the forward passes each model received.
/// </summary>
[Collection("SequentialFileIO")]   // the model-store env vars are process-global
public sealed class SchedulerModelBindingTests : IAsyncLifetime
{
    private const int Vocab = 32;
    private const int Layers = 2;
    private const int KvHeads = 2;
    private const int Head = 4;
    private const int Block = 4;
    private static readonly string[] EnvVars = ["DOTLLM_MODELS_DIR", "DOTLLM_PROFILES_DIR", "OLLAMA_MODELS", "HF_HUB_CACHE"];

    private readonly string _root = Path.Combine(Path.GetTempPath(), "dotllm-2116-" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, string?> _saved = new();
    private readonly List<IDisposable> _owned = [];
    private WebApplication? _app;
    private ServerState? _state;
    private HttpClient _http = new();

    public async Task InitializeAsync()
    {
        foreach (var v in EnvVars) _saved[v] = Environment.GetEnvironmentVariable(v);
        Environment.SetEnvironmentVariable("DOTLLM_MODELS_DIR", Path.Combine(_root, "models"));
        Environment.SetEnvironmentVariable("DOTLLM_PROFILES_DIR", Path.Combine(_root, "profiles"));
        Environment.SetEnvironmentVariable("OLLAMA_MODELS", Path.Combine(_root, "ollama"));
        Environment.SetEnvironmentVariable("HF_HUB_CACHE", Path.Combine(_root, "hub"));

        var builder = WebApplication.CreateSlimBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        _state = ServerStartup.CreateBareState(new ServerOptions { Model = "none", MaxResidentModels = 4 });
        builder.Services.AddSingleton(_state);
        _app = builder.Build();
        _app.UseRequestLifecycleLog();   // request scopes, so the #1023 activation grants actually exist (#2116 review)
        _app.MapDotLLMEndpoints(serveUi: false);
        // Per-model profiles: each model's own system prompt must be the one its prompt is rendered with.
        ModelProfileStore.Save("model-x", new ModelProfile { From = "acme/base-GGUF/base.gguf", System = "SYS-model-x" });
        ModelProfileStore.Save("model-y", new ModelProfile { From = "acme/base-GGUF/base.gguf", System = "SYS-model-y" });
        await _app.StartAsync();
        _http = new HttpClient { BaseAddress = new Uri(_app.Urls.First()), Timeout = TimeSpan.FromSeconds(60) };
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        if (_app is not null) await _app.DisposeAsync();
        _state?.Dispose();
        foreach (var d in _owned) d.Dispose();
        foreach (var (k, v) in _saved) Environment.SetEnvironmentVariable(k, v);
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    // ── fakes ──

    private static readonly ModelConfig Config = new()
    {
        VocabSize = Vocab, NumLayers = Layers, NumAttentionHeads = KvHeads, NumKvHeads = KvHeads, HiddenSize = Head * KvHeads,
        IntermediateSize = Head * 4, HeadDim = Head, MaxSequenceLength = 64, Architecture = DotLLM.Core.Configuration.Architecture.Llama,
    };

    /// <summary>Emits one token then EOS, and counts the forward passes it was given.</summary>
    private sealed class CountingModel : IModel, IEmbeddingModel
    {
        private readonly Dictionary<IKvCache, int> _steps = new(ReferenceEqualityComparer.Instance);
        private readonly Lock _lock = new();
        private int _forwards;

        private int _hiddenForwards;

        public int Forwards => Volatile.Read(ref _forwards);

        /// <summary>When set, every forward pass waits on it (after signalling <see cref="ForwardEntered"/>).</summary>
        public ManualResetEventSlim? ForwardGate { get; set; }
        public bool NeverEos { get; set; }
        public ManualResetEventSlim ForwardEntered { get; } = new(false);
        public int HiddenForwards => Volatile.Read(ref _hiddenForwards);

        /// <summary>Applies adapters (the stub ignores them), but its BATCHED forward does not carry them: the scheduler's Submit question refuses.</summary>
        public bool SupportsRuntimeLora => true;
        public void RequireBatchedAdapterAcceptable(DotLLM.Core.Lora.ILoraAdapter adapter) =>
            throw new DotLLM.Core.Lora.LoraNotSupportedException($"stub: the batched forward cannot carry adapter '{adapter.Name}'.");

        public unsafe ITensor ForwardHidden(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        {
            Interlocked.Increment(ref _hiddenForwards);
            int h = Config.HiddenSize;
            nint data = (nint)NativeMemory.AlignedAlloc((nuint)((long)tokenIds.Length * h * sizeof(float)), 64);
            new Span<float>((void*)data, tokenIds.Length * h).Fill(0.5f);
            return new UnmanagedTensor(new TensorShape(tokenIds.Length, h), DType.Float32, deviceId, data);
        }

        public ModelConfig Config => SchedulerModelBindingTests.Config;
        public long ComputeMemoryBytes => 0;

        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => Forward(tokenIds, positions, deviceId, null);

        public unsafe ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        {
            Interlocked.Increment(ref _forwards);
            ForwardEntered.Set();
            ForwardGate?.Wait(TimeSpan.FromSeconds(30));
            int batch = tokenIds.Length;
            int step;
            lock (_lock)
            {
                step = 0;
                if (kvCache is not null)
                {
                    _steps.TryGetValue(kvCache, out step);
                    _steps[kvCache] = step + 1;
                }
            }
            int emit = step < 1 || NeverEos ? 9 : 0;   // one token, then EOS (id 0), unless it is to run until cancelled

            nint logits = (nint)NativeMemory.AlignedAlloc((nuint)((long)batch * Vocab * sizeof(float)), 64);
            float* dst = (float*)logits;
            for (int b = 0; b < batch; b++)
            {
                for (int v = 0; v < Vocab; v++) dst[b * Vocab + v] = -10f;
                dst[b * Vocab + emit] = 10f;
            }

            if (kvCache is not null)
            {
                int stride = KvHeads * Head;
                long bytes = (long)batch * stride * sizeof(float);
                nint k = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64);
                nint val = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64);
                NativeMemory.Clear((void*)k, (nuint)bytes);
                NativeMemory.Clear((void*)val, (nuint)bytes);
                try
                {
                    for (int layer = 0; layer < Layers; layer++)
                        kvCache.Update(new TensorRef(batch, stride, DType.Float32, -1, k), new TensorRef(batch, stride, DType.Float32, -1, val), positions, layer);
                }
                finally { NativeMemory.AlignedFree((void*)k); NativeMemory.AlignedFree((void*)val); }
            }
            return new UnmanagedTensor(new TensorShape(batch, Vocab), DType.Float32, deviceId, logits);
        }

        public void Dispose() { }
    }

    /// <summary>Runs <see cref="Hook"/> once, the first time the request thread touches it.</summary>
    private sealed class OneShot
    {
        private Action? _action;
        public void Arm(Action action) => _action = action;
        public void Fire() => Interlocked.Exchange(ref _action, null)?.Invoke();
    }

    private sealed class FakeTokenizer(OneShot hook) : ITokenizer
    {
        public int VocabSize => Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => 0;
        /// <summary>Every text this model's tokenizer was asked to encode or count: what the model was handed.</summary>
        public ConcurrentQueue<string> Seen { get; } = new();
        public int[] Encode(string text) { hook.Fire(); Seen.Enqueue(text); return [3, 4, 5]; }
        public string Decode(ReadOnlySpan<int> tokenIds) => new('x', tokenIds.Length);
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => Decode(tokenIds);
        public string DecodeToken(int tokenId) => "x";
        public int CountTokens(string text) { hook.Fire(); Seen.Enqueue(text); return 3; }
    }

    private sealed class StubParser : IToolCallParser
    {
        public ToolCall[]? TryParse(string generatedText) => null;
        public bool IsToolCallStart(string text) => false;
    }

    private sealed class FakeTemplate(OneShot hook, string id) : IChatTemplate
    {
        public string Apply(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options)
        {
            hook.Fire();
            // Each model's template is visibly different: a prompt rendered by another model's template carries the wrong marker.
            return $"[fmt-{id}][think={options.EnableThinking}]\n" + string.Concat(messages.Select(m => m.Role + ": " + m.Content + "\n")) + "assistant:\n";
        }
    }

    private sealed record Fixture(string Id, CountingModel Model, FakeTokenizer Tokenizer, ResidentModelSnapshot Snapshot, OneShot Hook);

    /// <summary>A stashed model with a real scheduler behind it, or (with an adapter path) a "base + adapter" variant that has none.</summary>
    private Fixture Stash(string id, bool adapterVariant = false, IToolCallParser? parser = null)
    {
        var hook = new OneShot();
        var model = new CountingModel();
        var tokenizer = new FakeTokenizer(hook);
        var paged = new PagedKvCacheFactory(Layers, KvHeads, Head, Block, maxTotalTokens: 256);
        Func<ModelConfig, int, IKvCache> kv = (_, maxSeq) => paged.Create(maxSeq);
        var snapshot = new ResidentModelSnapshot
        {
            Key = id,
            Options = new ServerOptions
            {
                Model = id, ModelId = id, MaxResidentModels = 4,
                VariantAdapterPath = adapterVariant ? "adapter.gguf" : null,
            },
            Config = Config,
            ToolCallParser = parser,
            KvCacheFactory = kv,
            PagedFactory = paged,
            Model = model,
            Tokenizer = tokenizer,
            ChatTemplate = new FakeTemplate(hook, id),
            Generator = new TextGenerator(model, tokenizer, kv),
        };
        _state!.Residency.Stash(snapshot);
        return new Fixture(id, model, tokenizer, snapshot, hook);
    }

    private async Task Activate(string id) => Assert.Null(await _state!.EnsureActiveAsync(id, null, CancellationToken.None));

    /// <summary>After admission (the model is active) and before the request reads a scheduler, a concurrent request swaps to <paramref name="other"/>.</summary>
    private void SwapAwayOnFirstTouch(Fixture admitted, Fixture other) =>
        admitted.Hook.Arm(() => Assert.Null(_state!.EnsureActiveAsync(other.Id, null, CancellationToken.None).GetAwaiter().GetResult()));

    /// <summary>The swap lands right after admission, before the request renders its prompt or reads anything else of the model.</summary>
    private void SwapAwayRightAfterAdmission(Fixture other)
    {
        int fired = 0;
        _state!.AfterAdmission = _ =>
        {
            if (Interlocked.Exchange(ref fired, 1) == 0)
                Assert.Null(_state.EnsureActiveAsync(other.Id, null, CancellationToken.None).GetAwaiter().GetResult());
        };
    }

    // ── the race, per surface ──

    public static TheoryData<string, bool> Surfaces() => new()
    {
        { "completions", false }, { "completions", true },
        { "chat", false }, { "chat", true },
        { "messages", false }, { "messages", true },
        { "ollama", false }, { "ollama", true },
    };

    private static (string Path, string Body) Request(string surface, bool stream, string model) => surface switch
    {
        "completions" => ("/v1/completions", $$"""{"model":"{{model}}","prompt":"hello","max_tokens":4,"stream":{{Json(stream)}}}"""),
        "chat" => ("/v1/chat/completions", $$"""{"model":"{{model}}","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":{{Json(stream)}}}"""),
        "messages" => ("/v1/messages", $$"""{"model":"{{model}}","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"stream":{{Json(stream)}}}"""),
        "ollama" => ("/api/generate", $$"""{"model":"{{model}}","prompt":"hi","stream":{{Json(stream)}}}"""),
        _ => throw new ArgumentOutOfRangeException(nameof(surface)),
    };

    private static string Json(bool b) => b ? "true" : "false";

    private async Task<(int Status, string Body)> Post(string surface, bool stream, string model)
    {
        var (path, body) = Request(surface, stream, model);
        using var req = new HttpRequestMessage(HttpMethod.Post, path) { Content = new StringContent(body, Encoding.UTF8, "application/json") };
        req.Headers.Add("anthropic-version", "2023-06-01");
        using var resp = await _http.SendAsync(req);
        return ((int)resp.StatusCode, await resp.Content.ReadAsStringAsync());
    }

    [Theory]
    [MemberData(nameof(Surfaces))]
    public async Task RequestAdmittedForX_NeverRunsOnTheSchedulerOfTheModelSwappedInBeforeEnqueue(string surface, bool stream)
    {
        var x = Stash("model-x");
        var y = Stash("model-y");
        await Activate("model-x");
        SwapAwayOnFirstTouch(x, y);

        var (status, body) = await Post(surface, stream, "model-x");

        Assert.True(status == 200, $"status {status}: {body}");
        Assert.Equal(0, y.Model.Forwards);          // Y's scheduler never saw X's request
        Assert.True(x.Model.Forwards > 0, "X's request must have run on X's own model");
        Assert.Equal("model-x", _state!.Options.ModelId);   // and the request re-activated the model it was admitted for

        // #2116 gap 1: the prompt was rendered and measured with X's template and tokenizer, never Y's, and Y's tokenizer saw nothing.
        Assert.Empty(y.Tokenizer.Seen);
        if (surface is "chat" or "messages")
            Assert.All(x.Tokenizer.Seen, t => Assert.StartsWith("[fmt-model-x]", t, StringComparison.Ordinal));
    }

    [Theory]
    [MemberData(nameof(Surfaces))]
    public async Task PromptIsRenderedAndMeasuredWithTheAdmittedModel_WhenTheSwapLandsRightAfterAdmission(string surface, bool stream)
    {
        // #2116 gap 1: the swap lands before the handler reads the template or the tokenizer. Reading them live would render X's request
        // with Y's template (a "[fmt-model-y]" prompt) and measure it with Y's tokenizer, and hand that to X.
        var x = Stash("model-x");
        var y = Stash("model-y");
        await Activate("model-x");
        SwapAwayRightAfterAdmission(y);

        var (status, body) = await Post(surface, stream, "model-x");

        Assert.True(status == 200, $"status {status}: {body}");
        Assert.Empty(y.Tokenizer.Seen);
        Assert.NotEmpty(x.Tokenizer.Seen);
        if (surface is "chat" or "messages")
            Assert.All(x.Tokenizer.Seen, t => Assert.StartsWith("[fmt-model-x]", t, StringComparison.Ordinal));
        if (surface is "chat" or "messages" or "ollama")   // the profile's system prompt is the admitted model's, not the swapped-in one's
            Assert.All(x.Tokenizer.Seen, t => { Assert.Contains("SYS-model-x", t, StringComparison.Ordinal); Assert.DoesNotContain("SYS-model-y", t, StringComparison.Ordinal); });
        Assert.Equal(0, y.Model.Forwards);
        Assert.True(x.Model.Forwards > 0);
    }

    [Theory]
    [InlineData("completions", false)]
    [InlineData("completions", true)]
    [InlineData("chat", false)]
    [InlineData("chat", true)]
    [InlineData("messages", false)]
    [InlineData("messages", true)]
    [InlineData("ollama", false)]
    [InlineData("ollama", true)]
    public async Task AdapterVariantRequest_NeverRunsOnTheSchedulerOfTheBaseModelSwappedInBeforeEnqueue(string surface, bool stream)
    {
        // #2112/#2111: a "base + adapter" variant has no scheduler. A request admitted for it that finds the (scheduler-bearing) base live
        // after a swap must not be enqueued there: that would answer from the stock model without the adapter. It runs on the variant's
        // own generator, and succeeds.
        var variant = Stash("model-v", adapterVariant: true);
        var baseModel = Stash("model-b");
        await Activate("model-v");
        Assert.Null(_state!.Scheduler);
        SwapAwayOnFirstTouch(variant, baseModel);

        var (status, body) = await Post(surface, stream, "model-v");

        Assert.True(status == 200, $"status {status}: {body}");
        Assert.True(variant.Model.Forwards > 0, "the variant's own model must have run the request");
        Assert.Equal(0, baseModel.Model.Forwards);
        Assert.Empty(baseModel.Tokenizer.Seen);
        Assert.Equal("model-v", _state.Options.ModelId);
    }

    // ── the binding itself ──

    [Fact]
    public async Task Bind_ReturnsTheSchedulerAndTokenizerOfTheAdmittedModel_AsAPair()
    {
        var x = Stash("model-x");
        Stash("model-y");
        await Activate("model-x");
        var live = _state!.Scheduler;

        var binding = await _state.BindSchedulerAsync("model-x", CancellationToken.None);

        Assert.NotNull(binding);
        Assert.Same(live, binding!.Scheduler);
        Assert.Same(x.Tokenizer, binding.Tokenizer);
        Assert.Equal("model-x", binding.ModelId);
    }

    [Fact]
    public async Task Bind_AfterASwap_ReactivatesTheAdmittedModel_AndNeverReturnsTheOtherModelsScheduler()
    {
        var x = Stash("model-x");
        var y = Stash("model-y");
        await Activate("model-x");
        await Activate("model-y");
        var yScheduler = _state!.Scheduler;

        var binding = await _state.BindSchedulerAsync("model-x", CancellationToken.None);

        Assert.NotNull(binding);
        Assert.NotSame(yScheduler, binding!.Scheduler);
        Assert.Same(x.Tokenizer, binding.Tokenizer);
        Assert.NotSame(y.Tokenizer, binding.Tokenizer);
        Assert.Same(_state.Scheduler, binding.Scheduler);
        Assert.Equal("model-x", _state.Options.ModelId);
    }

    [Fact]
    public async Task Bind_ForAnAdapterVariant_IsNull_EvenWhenAnotherModelWithASchedulerIsLive()
    {
        Stash("model-v", adapterVariant: true);
        Stash("model-b");
        await Activate("model-b");
        Assert.NotNull(_state!.Scheduler);

        var binding = await _state.BindSchedulerAsync("model-v", CancellationToken.None);

        Assert.Null(binding);                                  // no scheduler for the variant: the caller takes the generator path
        Assert.Equal("model-v", _state.Options.ModelId);       // and the variant, not the base, is what is active
        Assert.Null(_state.Scheduler);
    }

    [Fact]
    public async Task Bind_ForAModelThatCannotBeReactivated_Throws_InsteadOfReturningTheLiveScheduler()
    {
        Stash("model-y");
        await Activate("model-y");

        await Assert.ThrowsAsync<ModelUnavailableException>(() => _state!.BindSchedulerAsync("owner/repo/gone-2116.gguf", CancellationToken.None));
    }

    [Fact]
    public async Task ActivateForRequest_ReturnsTheIdItActivated()
    {
        Stash("model-x");
        Stash("model-y");

        var (errorX, idX, _) = await _state!.ActivateForRequestAsync("model-x", null, CancellationToken.None);
        var (errorY, idY, viewY) = await _state.ActivateForRequestAsync("model-y", null, CancellationToken.None);
        var (errorKeep, idKeep, _) = await _state.ActivateForRequestAsync(null, null, CancellationToken.None);
        Assert.Same(_state.Tokenizer, viewY.Tokenizer);

        Assert.Null(errorX); Assert.Equal("model-x", idX);
        Assert.Null(errorY); Assert.Equal("model-y", idY);
        Assert.Null(errorKeep); Assert.Equal("model-y", idKeep);   // no model named: the active one
    }

    // ── gap 2: a scheduler disposed by a swap after it was bound ──

    [Fact]
    public async Task EnqueueOnASchedulerSwappedOutAfterBinding_IsModelUnavailable_NotAnObjectDisposedFailure()
    {
        Stash("model-x");
        var y = Stash("model-y");
        await Activate("model-x");
        var binding = await _state!.BindSchedulerAsync("model-x", CancellationToken.None);
        await Activate("model-y");    // disposes X's scheduler

        var request = new InferenceRequest { TokenIds = [3, 4, 5], Options = new InferenceOptions { MaxTokens = 4 } };
        var ex = await Assert.ThrowsAsync<ModelUnavailableException>(() =>
            _state.EnqueueTrackedAsync(binding!.Scheduler, request, CancellationToken.None, binding.ModelId));
        Assert.Contains("model-x", ex.Message, StringComparison.Ordinal);
        Assert.Equal(0, y.Model.Forwards);
    }

    [Fact]
    public async Task StreamOnASchedulerSwappedOutAfterBinding_IsModelUnavailable()
    {
        Stash("model-x");
        Stash("model-y");
        await Activate("model-x");
        var binding = await _state!.BindSchedulerAsync("model-x", CancellationToken.None);
        await Activate("model-y");

        var source = ServerState.SchedulerStream(_state, binding!.Scheduler, new Microsoft.AspNetCore.Http.DefaultHttpContext(),
            [3, 4, 5], new InferenceOptions { MaxTokens = 4 }, binding.ModelId);

        await Assert.ThrowsAsync<ModelUnavailableException>(async () =>
        {
            await foreach (var _ in source(CancellationToken.None)) { }
        });
    }

    // ── #2143: a refusal at the scheduler's Submit is a 400 lora_not_supported, never a 500 ──

    private static DotLLM.Core.Lora.LoraAdapter StubAdapter() => new("a", 1, 1f, ["q_proj"]);

    [Fact]
    public async Task EnqueueWithAnAdapterTheBatchedForwardCannotCarry_IsRefusedAtSubmit_BeforeAnyForward()
    {
        var x = Stash("model-x");
        await Activate("model-x");
        var binding = await _state!.BindSchedulerAsync("model-x", CancellationToken.None);
        var request = new InferenceRequest { TokenIds = [3, 4, 5], Options = new InferenceOptions { MaxTokens = 4 }, Adapter = StubAdapter() };

        await Assert.ThrowsAsync<DotLLM.Core.Lora.LoraNotSupportedException>(() =>
            _state.EnqueueTrackedAsync(binding!.Scheduler, request, CancellationToken.None, binding.ModelId));
        Assert.Equal(0, x.Model.Forwards);
    }

    [Fact]
    public async Task StreamWithAnAdapterTheBatchedForwardCannotCarry_IsRefusedAtSubmit_BeforeAnyForward()
    {
        var x = Stash("model-x");
        await Activate("model-x");
        var binding = await _state!.BindSchedulerAsync("model-x", CancellationToken.None);
        int released = 0;
        var lease = new DotLLM.Core.Lora.LoraAdapterLease(StubAdapter(), () => released++);
        var source = ServerState.SchedulerStream(_state, binding!.Scheduler, new Microsoft.AspNetCore.Http.DefaultHttpContext(),
            [3, 4, 5], new InferenceOptions { MaxTokens = 4 }, binding.ModelId, lease);

        await Assert.ThrowsAsync<DotLLM.Core.Lora.LoraNotSupportedException>(async () =>
        {
            await foreach (var _ in source(CancellationToken.None)) { }
        });
        Assert.Equal(0, x.Model.Forwards);
        // The scheduler's own lease, taken at Submit, was released by the refusal: the handler's is now the only hold (#2143).
        lease.Dispose();
        Assert.Equal(1, released);
    }

    /// <summary>The pipeline maps the refusal the scheduler throws (non-streaming: before the response starts) to a 400 with the stable code, on the OpenAI and the Messages surfaces.</summary>
    [Theory]
    [InlineData("/v1/chat/completions", "lora_not_supported")]
    [InlineData("/v1/messages", "invalid_request_error")]
    public async Task ALoraRefusalFromTheScheduler_IsA400_NotA500(string path, string expectedInBody)
    {
        var builder = new ApplicationBuilder(new ServiceCollection().BuildServiceProvider());
        ModelUnavailableException.UseModelUnavailableHandler(builder);
        builder.Run(_ => throw new DotLLM.Core.Lora.LoraNotSupportedException("stub: the batched forward cannot carry adapter 'a'."));
        var pipeline = builder.Build();

        var ctx = new Microsoft.AspNetCore.Http.DefaultHttpContext();
        ctx.Request.Path = path;
        var body = new MemoryStream();
        ctx.Response.Body = body;
        await pipeline(ctx);

        Assert.Equal(400, ctx.Response.StatusCode);
        string text = Encoding.UTF8.GetString(body.ToArray());
        Assert.Contains(expectedInBody, text, StringComparison.Ordinal);
        Assert.Contains("cannot carry adapter", text, StringComparison.Ordinal);
    }

    // ── gap 3: count_tokens and embeddings read the activated model's tokenizer/template/config as one view ──

    [Fact]
    public async Task CountTokens_UsesTheAdmittedModelsTemplateAndTokenizer_EvenIfASwapLandsMidRequest()
    {
        var x = Stash("model-x");
        var y = Stash("model-y");
        await Activate("model-x");
        SwapAwayRightAfterAdmission(y);

        using var req = new HttpRequestMessage(HttpMethod.Post, "/v1/messages/count_tokens")
        {
            Content = new StringContent("""{"model":"model-x","messages":[{"role":"user","content":"hi"}]}""", Encoding.UTF8, "application/json"),
        };
        req.Headers.Add("anthropic-version", "2023-06-01");
        using var resp = await _http.SendAsync(req);

        Assert.True(resp.IsSuccessStatusCode, await resp.Content.ReadAsStringAsync());
        Assert.Empty(y.Tokenizer.Seen);
        Assert.All(x.Tokenizer.Seen, t => Assert.StartsWith("[fmt-model-x]", t, StringComparison.Ordinal));
        Assert.NotEmpty(x.Tokenizer.Seen);
    }

    [Fact]
    public async Task Embeddings_TokenizeAndRunOnTheAdmittedModel_EvenIfASwapLandsMidRequest()
    {
        var x = Stash("model-x");
        var y = Stash("model-y");
        await Activate("model-x");
        SwapAwayRightAfterAdmission(y);

        using var resp = await _http.PostAsync("/v1/embeddings",
            new StringContent("""{"model":"model-x","input":"hello","pooling":"last"}""", Encoding.UTF8, "application/json"));

        Assert.True(resp.IsSuccessStatusCode, await resp.Content.ReadAsStringAsync());
        Assert.Empty(y.Tokenizer.Seen);
        Assert.NotEmpty(x.Tokenizer.Seen);
        Assert.Equal(0, y.Model.HiddenForwards);
        Assert.True(x.Model.HiddenForwards > 0);
        Assert.Equal("model-x", _state!.Options.ModelId);
    }

    // ── #2116 review: the activation grant survives binding ──

    [Fact]
    public async Task ARequestForAnotherModel_WaitsForTheGrantOfASchedulerRequestThatJustActivated_AndDoesNotCancelItMidGeneration()
    {
        // Y is active; a request for X swaps Y -> X (it now holds the #1023 activation grant) and starts generating on X's scheduler, which
        // is blocked inside its first forward pass. A request for Y arrives meanwhile. The grant must hold it back: swapping now would
        // dispose X's scheduler under the running generation (a 500 with an empty body, or a truncated stream).
        var x = Stash("model-x");
        Stash("model-y");
        await Activate("model-y");
        x.Model.ForwardGate = new ManualResetEventSlim(false);

        var post = Post("completions", false, "model-x");
        for (int i = 0; i < 3000 && !x.Model.ForwardEntered.IsSet; i++) await Task.Delay(10);
        Assert.True(x.Model.ForwardEntered.IsSet, "X's request never reached its scheduler");

        // The grant exists (the request scope is real) and is still held while the request generates on the scheduler.
        Assert.Contains("activated model-x", _state!.GetStatus().BusyWith, StringComparison.Ordinal);

        var yActivation = _state!.EnsureActiveAsync("model-y", null, CancellationToken.None);
        await Task.Delay(500);
        Assert.False(yActivation.IsCompleted, "the swap to Y must wait for X's activation grant, not run under X's generation");
        Assert.Contains("activated model-x", _state.GetStatus().BusyWith, StringComparison.Ordinal);   // still held: the swap did not start
        Assert.Equal("model-x", _state.Options.ModelId);

        x.Model.ForwardGate.Set();
        var (status, body) = await post;
        Assert.True(status == 200, $"status {status}: {body}");
        Assert.Null(await yActivation.WaitAsync(TimeSpan.FromSeconds(30)));   // and Y gets its turn once X's request has ended
        Assert.Equal("model-y", _state.Options.ModelId);
    }

    [Fact]
    public async Task ASwapDuringGeneration_SurfacesAsModelUnavailable_NotACancellationOrA500()
    {
        // The grant is a courtesy with a time limit; a swap that does land mid-generation (idle sweep, explicit load) disposes the
        // scheduler and cancels its sequences while the request's own token is untouched: that is a 503, not an OperationCanceledException.
        var x = Stash("model-x");
        Stash("model-y");
        await Activate("model-x");
        var binding = await _state!.BindSchedulerAsync("model-x", CancellationToken.None);
        x.Model.ForwardGate = new ManualResetEventSlim(false);
        x.Model.NeverEos = true;   // keeps generating until the swap cancels it
        var request = new InferenceRequest { TokenIds = [3, 4, 5], Options = new InferenceOptions { MaxTokens = 50 } };
        var pending = _state.EnqueueTrackedAsync(binding!.Scheduler, request, CancellationToken.None, binding.ModelId);
        for (int i = 0; i < 3000 && !x.Model.ForwardEntered.IsSet; i++) await Task.Delay(10);

        var swap = Activate("model-y");     // waits for the blocked step, then disposes X's scheduler
        await Task.Delay(100);
        x.Model.ForwardGate.Set();

        await Assert.ThrowsAsync<ModelUnavailableException>(() => pending);
        await swap;
    }

    // ── #2116 review: the tool-call parser is the admitted model's ──

    [Theory]
    [InlineData("chat")]
    [InlineData("messages")]
    public async Task ToolChoiceConstraint_UsesTheAdmittedModelsToolCallParser_WhenTheSwapLandsRightAfterAdmission(string surface)
    {
        // X has a tool-call parser, Y has none. tool_choice "required" constrains decoding only with a parser, and a constrained request
        // renders with thinking off: the prompt X sees must carry think=False. Reading Y's (absent) parser renders it with no constraint.
        var x = Stash("model-x", parser: new StubParser());
        var y = Stash("model-y");
        await Activate("model-x");
        SwapAwayRightAfterAdmission(y);

        string path, body;
        if (surface == "chat")
        {
            path = "/v1/chat/completions";
            body = """{"model":"model-x","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"required"}""";
        }
        else
        {
            path = "/v1/messages";
            body = """{"model":"model-x","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","description":"d","input_schema":{"type":"object"}}],"tool_choice":{"type":"any"}}""";
        }
        using var req = new HttpRequestMessage(HttpMethod.Post, path) { Content = new StringContent(body, Encoding.UTF8, "application/json") };
        req.Headers.Add("anthropic-version", "2023-06-01");
        using var resp = await _http.SendAsync(req);   // the status is not the point: constrained decoding on a stub vocabulary may refuse

        Assert.NotEmpty(x.Tokenizer.Seen);
        Assert.All(x.Tokenizer.Seen, t => Assert.Contains("[think=False]", t, StringComparison.Ordinal));
        Assert.Empty(y.Tokenizer.Seen);
    }
}
