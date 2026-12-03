using System.Globalization;
using System.Net.Http.Headers;
using System.Runtime.InteropServices;
using System.Text;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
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
        _app.MapDotLLMEndpoints(serveUi: false);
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
    private sealed class CountingModel : IModel
    {
        private readonly Dictionary<IKvCache, int> _steps = new(ReferenceEqualityComparer.Instance);
        private readonly Lock _lock = new();
        private int _forwards;

        public int Forwards => Volatile.Read(ref _forwards);
        public ModelConfig Config => SchedulerModelBindingTests.Config;
        public long ComputeMemoryBytes => 0;

        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => Forward(tokenIds, positions, deviceId, null);

        public unsafe ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        {
            Interlocked.Increment(ref _forwards);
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
            int emit = step < 1 ? 9 : 0;   // one token, then EOS (id 0)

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
        public int[] Encode(string text) { hook.Fire(); return [3, 4, 5]; }
        public string Decode(ReadOnlySpan<int> tokenIds) => new('x', tokenIds.Length);
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => Decode(tokenIds);
        public string DecodeToken(int tokenId) => "x";
        public int CountTokens(string text) { hook.Fire(); return 3; }
    }

    private sealed class FakeTemplate(OneShot hook) : IChatTemplate
    {
        public string Apply(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options)
        {
            hook.Fire();
            return string.Concat(messages.Select(m => m.Role + ": " + m.Content + "\n")) + "assistant:\n";
        }
    }

    private sealed record Fixture(string Id, CountingModel Model, FakeTokenizer Tokenizer, ResidentModelSnapshot Snapshot, OneShot Hook);

    /// <summary>A stashed model with a real scheduler behind it, or (with an adapter path) a "base + adapter" variant that has none.</summary>
    private Fixture Stash(string id, bool adapterVariant = false)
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
            KvCacheFactory = kv,
            PagedFactory = paged,
            Model = model,
            Tokenizer = tokenizer,
            ChatTemplate = new FakeTemplate(hook),
            Generator = new TextGenerator(model, tokenizer, kv),
        };
        _state!.Residency.Stash(snapshot);
        return new Fixture(id, model, tokenizer, snapshot, hook);
    }

    private async Task Activate(string id) => Assert.Null(await _state!.EnsureActiveAsync(id, null, CancellationToken.None));

    /// <summary>After admission (the model is active) and before the request reads a scheduler, a concurrent request swaps to <paramref name="other"/>.</summary>
    private void SwapAwayOnFirstTouch(Fixture admitted, Fixture other) =>
        admitted.Hook.Arm(() => Assert.Null(_state!.EnsureActiveAsync(other.Id, null, CancellationToken.None).GetAwaiter().GetResult()));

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
    }

    [Theory]
    [InlineData("completions", false)]
    [InlineData("completions", true)]
    [InlineData("chat", false)]
    [InlineData("messages", false)]
    [InlineData("ollama", false)]
    public async Task AdapterVariantRequest_NeverRunsOnTheSchedulerOfTheBaseModelSwappedInBeforeEnqueue(string surface, bool stream)
    {
        // #2112/#2111: a "base + adapter" variant has no scheduler. A request admitted for it that finds the (scheduler-bearing) base live
        // after a swap must not be enqueued there: that would answer from the stock model without the adapter.
        var variant = Stash("model-v", adapterVariant: true);
        var baseModel = Stash("model-b");
        await Activate("model-v");
        Assert.Null(_state!.Scheduler);
        SwapAwayOnFirstTouch(variant, baseModel);

        await Post(surface, stream, "model-v");

        Assert.Equal(0, baseModel.Model.Forwards);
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

        var (errorX, idX) = await _state!.ActivateForRequestAsync("model-x", null, CancellationToken.None);
        var (errorY, idY) = await _state.ActivateForRequestAsync("model-y", null, CancellationToken.None);
        var (errorKeep, idKeep) = await _state.ActivateForRequestAsync(null, null, CancellationToken.None);

        Assert.Null(errorX); Assert.Equal("model-x", idX);
        Assert.Null(errorY); Assert.Equal("model-y", idY);
        Assert.Null(errorKeep); Assert.Equal("model-y", idKeep);   // no model named: the active one
    }
}
