using System.Text;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.Neutrino2;
using DotLLM.Server;
using DotLLM.Tokenizers;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>
/// The CLI / server load path of Neutrino-2 (#2511): detection and resolution of a model directory, the config built from the Mac container's embedded HF
/// config, and (real weights, skipped when absent) that the GGUF-free load produces the same config, token ids and greedy ids as the GGUF-skeleton test harness.
/// </summary>
public sealed class Neutrino2LoadPathTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _root = Directory.CreateTempSubdirectory("dotllm-n2-load-").FullName;

    public Neutrino2LoadPathTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_root, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Dir(string name) => Directory.CreateDirectory(Path.Combine(_root, name)).FullName;

    private static void Container(string path, Neutrino2Flavor flavor) =>
        File.WriteAllBytes(path, [.. (flavor == Neutrino2Flavor.Mac ? "FV51MAC1"u8 : "FERMV510"u8).ToArray(), 0, 0, 0, 0]);

    private string FullDir(string name, string tokenizerText = "{}", string templateText = "t")
    {
        string d = Dir(name);
        Container(Path.Combine(d, "neutrino-2-mac.weights"), Neutrino2Flavor.Mac);
        Container(Path.Combine(d, "neutrino-2-server.weights"), Neutrino2Flavor.Server);
        File.WriteAllText(Path.Combine(d, "tokenizer.json"), tokenizerText);
        File.WriteAllText(Path.Combine(d, "chat_template.jinja"), templateText);
        return d;
    }

    // ───────────── detection and resolution (weightless) ─────────────

    [Fact]
    public void Directory_WithBothContainersAndCompanions_Resolves()
    {
        string d = FullDir("ok");
        Assert.True(Neutrino2Resolver.TryResolve(d, out var dist, out var err));
        Assert.Null(err);
        Assert.Equal(d, dist!.Directory);
        Assert.EndsWith("neutrino-2-mac.weights", dist.MacPath);
        Assert.EndsWith("neutrino-2-server.weights", dist.ServerPath);
    }

    [Fact]
    public void ContainerFilePath_ResolvesToItsDirectory()
    {
        string d = FullDir("file");
        Assert.True(Neutrino2Resolver.TryResolve(Path.Combine(d, "neutrino-2-server.weights"), out var dist, out _));
        Assert.Equal(d, dist!.Directory);
    }

    [Fact]
    public void Detection_IsByMagic_NotByFileName()
    {
        string d = Dir("renamed");
        Container(Path.Combine(d, "a.weights"), Neutrino2Flavor.Server);
        Container(Path.Combine(d, "b.weights"), Neutrino2Flavor.Mac);
        File.WriteAllText(Path.Combine(d, "tokenizer.json"), "{}");
        File.WriteAllText(Path.Combine(d, "chat_template.jinja"), "t");
        Assert.True(Neutrino2Resolver.TryResolve(d, out var dist, out _));
        Assert.EndsWith("b.weights", dist!.MacPath);    // the Mac one is "b", though "a" sorts first
        Assert.EndsWith("a.weights", dist.ServerPath);
    }

    [Fact]
    public void NotNeutrino2_FallsThrough()
    {
        string d = Dir("other");
        File.WriteAllBytes(Path.Combine(d, "x.weights"), "SOMETHNG"u8.ToArray());   // a .weights file of another format
        File.WriteAllBytes(Path.Combine(d, "m.gguf"), "GGUF"u8.ToArray());
        Assert.False(Neutrino2Resolver.TryResolve(d, out var dist, out var err));
        Assert.Null(dist); Assert.Null(err);
        Assert.False(Neutrino2Resolver.TryResolve(Path.Combine(d, "m.gguf"), out _, out _));
        Assert.False(Neutrino2Resolver.TryResolve("Qwen/Qwen3-0.6B-GGUF", out _, out _, Dir("empty-models"), Dir("empty-hub")));
        Assert.False(Neutrino2Resolver.TryResolve("", out _, out _));
    }

    [Fact]
    public void MissingServerContainer_IsRefusedWithTheFileAndTheFix()
    {
        string d = Dir("half");
        Container(Path.Combine(d, "neutrino-2-mac.weights"), Neutrino2Flavor.Mac);
        Assert.True(Neutrino2Resolver.TryResolve(d, out var dist, out var err));
        Assert.Null(dist);
        Assert.Contains("server container", err);
        Assert.Contains("hf download FermionResearch/Neutrino-2", err);
    }

    [Fact]
    public void SeveralContainersOfOneFlavour_AreAmbiguous()
    {
        string d = FullDir("draft");
        Container(Path.Combine(d, "neutrino-2-draft-mac-v4.weights"), Neutrino2Flavor.Mac);
        Assert.True(Neutrino2Resolver.TryResolve(d, out var dist, out var err));
        Assert.Null(dist);
        Assert.Contains("ambiguous", err);
    }

    [Fact]
    public void RepoIdProbe_IsCaseInsensitive_LikeTheRepoIdCheck()
    {
        string store = Dir("store");
        string d = Path.Combine(store, "FermionResearch", "Neutrino-2");
        Directory.CreateDirectory(d);
        Container(Path.Combine(d, "neutrino-2-mac.weights"), Neutrino2Flavor.Mac);
        Container(Path.Combine(d, "neutrino-2-server.weights"), Neutrino2Flavor.Server);
        File.WriteAllText(Path.Combine(d, "tokenizer.json"), "{}");
        File.WriteAllText(Path.Combine(d, "chat_template.jinja"), "t");
        Assert.True(Neutrino2Resolver.TryResolve("fermionresearch/NEUTRINO-2", out var dist, out var err, modelsDir: store, hubCache: Dir("empty-hub")), err);
        Assert.NotNull(dist);
    }

    [Fact]
    public async Task ARefusal_IsReportedOnce_NeverFollowedByAGenericNotFound()
    {
        string d = FullDir("refuse");
        Container(Path.Combine(d, "neutrino-2-draft-mac-v4.weights"), Neutrino2Flavor.Mac);   // ambiguous: a refusal
        Assert.Null(ServerStartup.ResolveModelPath(d, null));
        string msg = ServerStartup.NotFoundMessage(d);
        Assert.Contains("ambiguous", msg);
        Assert.DoesNotContain("Model not found", msg);
        Assert.Null(await ServerStartup.ResolveOrPullAsync(d, null, autoPull: true, CancellationToken.None));   // never auto-pulled either
    }

    [Fact]
    public void MissingTokenizerAndTemplate_AreRefusedByName_NeverBorrowed()
    {
        string d = Dir("bare");
        Container(Path.Combine(d, "neutrino-2-mac.weights"), Neutrino2Flavor.Mac);
        Container(Path.Combine(d, "neutrino-2-server.weights"), Neutrino2Flavor.Server);
        // Another model's files sitting nearby must not be picked up.
        string other = Dir("some-other-model");
        File.WriteAllText(Path.Combine(other, "tokenizer.json"), "{}");
        File.WriteAllText(Path.Combine(other, "chat_template.jinja"), "t");
        Assert.True(Neutrino2Resolver.TryResolve(d, out var dist, out var err, companionDir: null));
        Assert.Null(dist);
        Assert.Contains("tokenizer.json", err); Assert.Contains("chat_template.jinja", err);
        Assert.Contains(Neutrino2Distribution.CompanionDirEnv, err);
    }

    [Fact]
    public void CompanionDirectory_FillsOnlyWhatTheModelDirectoryLacks_AndNeverOverridesIt()
    {
        string d = FullDir("own", tokenizerText: "{\"own\":1}", templateText: "own-template");
        File.Delete(Path.Combine(d, "chat_template.jinja"));
        string comp = Dir("comp");
        File.WriteAllText(Path.Combine(comp, "tokenizer.json"), "{\"companion\":1}");
        File.WriteAllText(Path.Combine(comp, "chat_template.jinja"), "companion-template");
        Assert.True(Neutrino2Resolver.TryResolve(d, out var dist, out var err, companionDir: comp));
        Assert.Null(err);
        // The tokenizer is the distribution's own; only the missing template comes from the companion.
        Assert.Equal(Path.Combine(d, "tokenizer.json"), dist!.TokenizerPath);
        Assert.Equal(Path.Combine(comp, "chat_template.jinja"), dist.ChatTemplatePath);
        Assert.Contains("own", File.ReadAllText(dist.TokenizerPath!));
    }

    [Fact]
    public void HubId_ResolvesFromModelStoreAndHubCache_AndIsNotDownloaded()
    {
        string models = Dir("models");
        string hub = Dir("hub");
        // not present anywhere: the Fermion id is a Neutrino-2 reference with a "download it yourself" refusal; another id falls through
        Assert.True(Neutrino2Resolver.TryResolve("FermionResearch/Neutrino-2", out var none, out var err, models, hub));
        Assert.Null(none); Assert.Contains("not downloaded", err); Assert.Contains("never downloads", err);

        // HF hub cache layout
        string snap = Path.Combine(hub, "models--FermionResearch--Neutrino-2", "snapshots", "abc123");
        Directory.CreateDirectory(snap);
        Container(Path.Combine(snap, "neutrino-2-mac.weights"), Neutrino2Flavor.Mac);
        Container(Path.Combine(snap, "neutrino-2-server.weights"), Neutrino2Flavor.Server);
        File.WriteAllText(Path.Combine(snap, "tokenizer.json"), "{}");
        File.WriteAllText(Path.Combine(snap, "chat_template.jinja"), "t");
        Assert.True(Neutrino2Resolver.TryResolve("FermionResearch/Neutrino-2", out var viaHub, out _, models, hub));
        Assert.Equal(snap, viaHub!.Directory);
        Assert.Equal("FermionResearch/Neutrino-2", viaHub.Id);

        // the dotLLM model store wins when both exist
        string store = Path.Combine(models, "FermionResearch", "Neutrino-2");
        Directory.CreateDirectory(store);
        foreach (string f in Directory.GetFiles(snap)) File.Copy(f, Path.Combine(store, Path.GetFileName(f)));
        Assert.True(Neutrino2Resolver.TryResolve("FermionResearch/Neutrino-2", out var viaStore, out _, models, hub));
        Assert.Equal(store, viaStore!.Directory);
    }

    // ───────────── config from the Mac container's embedded HF config (weightless) ─────────────

    private const string TextConfig = """
        {"config":{"text_config":{"hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,
        "d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,
        "rel_l2_clip_threshold":8.0,"local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"sconv_kernel_size":4,"unpadded_vocab_size":200058,
        "final_logit_softcapping":30.0,"swa_head_dim":128,"swa_num_attention_heads":24,"swa_num_key_value_heads":8,"sliding_window_size":1024,
        "n_layers_per_attn_res_block":6,"n_routed_experts":128,"num_experts_per_tok":8,"n_shared_experts":0,"intermediate_size":1152,"mlp_gate_softcap":4.0,
        "mlp_up_softcap":25.0,"route_scale":8.0,"use_gate_bias":true,"model_max_length":1048576,
        "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64,"is_varloop":false}}}}
        """;

    [Fact]
    public void Config_IsBuiltFromTheEmbeddedHfConfig()
    {
        using var doc = JsonDocument.Parse(TextConfig);
        var c = Neutrino2ConfigExtractor.Extract(doc.RootElement, "TEMPLATE", maxPositions: 131072);
        Assert.Equal(DotLLM.Core.Configuration.Architecture.Inkling2, c.Architecture);
        Assert.Equal(200058, c.VocabSize);          // unpadded: the tokenizer's vocabulary
        Assert.Equal(201024, c.Inkling2!.PaddedVocabSize);
        Assert.Equal((2304, 24, 24, 8, 128), (c.HiddenSize, c.NumLayers, c.NumAttentionHeads, c.NumKvHeads, c.HeadDim));
        Assert.Equal((6, 18, 3, 64), (c.Inkling2.LoopStart, c.Inkling2.LoopEnd, c.Inkling2.LoopPasses, c.Inkling2.LoopGateRank));
        Assert.Equal((128, 8, 1152, 8f), (c.Inkling2.ExpertCount, c.Inkling2.ExpertUsedCount, c.Inkling2.ExpertFfLength, c.Inkling2.ExpertWeightsScale));
        Assert.Equal((4f, 25f, 30f), (c.Inkling2.SituBeta, c.Inkling2.SituLinearBeta, c.Inkling2.FinalLogitSoftcap));
        Assert.Equal(20, c.Inkling2.IsLocalLayer.Count(x => x));
        Assert.False(c.Inkling2.IsLocalLayer[5]); Assert.True(c.Inkling2.IsLocalLayer[22]); Assert.False(c.Inkling2.IsLocalLayer[23]);
        Assert.Equal("TEMPLATE", c.ChatTemplate);
        Assert.Equal(131072, c.MaxSequenceLength);
    }

    [Theory]
    [InlineData("\"n_shared_experts\":0", "\"n_shared_experts\":1", "shared experts")]
    [InlineData("\"is_varloop\":false", "\"is_varloop\":true", "is_varloop")]
    [InlineData("\"swa_head_dim\":128", "\"swa_head_dim\":64", "swa_head_dim")]
    [InlineData("\"core_start\":6", "\"core_start\":5", "loop core")]
    public void Config_RefusesWhatTheHostCannotRun(string from, string to, string expected)
    {
        using var doc = JsonDocument.Parse(TextConfig.Replace(from, to));
        var ex = Assert.ThrowsAny<Exception>(() => Neutrino2ConfigExtractor.Extract(doc.RootElement, "t", null));
        Assert.Contains(expected, ex.Message);
    }

    // ───────────── real weights (skipped when absent) ─────────────

    private static Neutrino2Distribution? RealDistribution()
    {
        string? env = Environment.GetEnvironmentVariable("DOTLLM_NEUTRINO2_DIR");
        string arg = string.IsNullOrEmpty(env) ? Neutrino2Distribution.RepoId : env;
        return Neutrino2Resolver.TryResolve(arg, out var d, out _) ? d : null;
    }

    private static ITokenizer GgufTokenizerFor(GgufFile f) => GgufBpeTokenizerFactory.Load(f.Metadata);

    [SkippableFact]
    public void RealWeights_ConfigAndTokenizerMatchTheGgufSkeleton_WithoutOpeningIt()
    {
        var dist = RealDistribution();
        Skip.If(dist is null, "Neutrino-2 distribution not found");
        var g = TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf");
        Skip.IfNot(g.Found, "Inkling-2-Mini-NVFP4.gguf not found (the oracle for the config and tokenizer)");
        var (config, tok) = dist!.LoadSkeleton();
        using var gguf = GgufFile.Open(TestModelSizeCap.Gate(g.Path!)!);
        var oracle = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var oracleTok = GgufTokenizerFor(gguf);

        // every field of the config except the window the two releases declare differently (reported, not asserted)
        _out.WriteLine($"MaxSequenceLength: neutrino {config.MaxSequenceLength}, gguf {oracle.MaxSequenceLength}");
        var a = config with { MaxSequenceLength = 0, ChatTemplate = null, Inkling2 = null };
        var b = oracle with { MaxSequenceLength = 0, ChatTemplate = null, Inkling2 = null };
        Assert.Equal(b, a);
        var ia = config.Inkling2!; var ib = oracle.Inkling2!;
        Assert.Equal(ib.IsLocalLayer, ia.IsLocalLayer);
        Assert.Equal(ib with { IsLocalLayer = [] }, ia with { IsLocalLayer = [] });
        Assert.NotEmpty(config.ChatTemplate!);

        foreach (string text in new[] { "The capital of France is", "Hello, world! 12345 and 1234567", "def f(x):\n    return x*2\n", "naïve café — 日本語 🙂", "  leading  spaces\n\n\nand lines", "<|message_user|><|content_text|>Hi<|end_message|><|message_model|>" })
            Assert.Equal(oracleTok.Encode(text).ToArray(), tok.Encode(text).ToArray());
        Assert.Equal(oracleTok.EosTokenId, tok.EosTokenId);
        _out.WriteLine($"template: neutrino {config.ChatTemplate!.Length} chars, gguf {oracle.ChatTemplate?.Length}; equal={config.ChatTemplate == oracle.ChatTemplate}");
    }

    /// <summary>Greedy ids of <paramref name="model"/> for <paramref name="prompt"/>: prefill then one token per step.</summary>
    private static int[] Greedy(IModel model, int[] prompt, int n, DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        var ids = new List<int>(prompt);
        var gen = new List<int>();
        int fed = 0;
        for (int step = 0; step < n; step++)
        {
            int[] feed = ids.Skip(fed).ToArray();
            int[] pos = Enumerable.Range(fed, feed.Length).ToArray();
            using var t = model.Forward(feed, pos, -1, null, adapter);
            int rows = (int)t.Shape[0];
            int V = model.Config.VocabSize;
            int best = 0;
            unsafe
            {
                var row = new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * V, V);
                for (int v = 1; v < V; v++) if (row[v] > row[best]) best = v;
            }
            fed = ids.Count;
            ids.Add(best); gen.Add(best);
        }
        return [.. gen];
    }

    private const string Prompt = "The capital of France is";
    private const int NewTokens = 4;

    private static int[] HarnessGreedy(int[] prompt)
    {
        using var h = Neutrino2Oracle.Load(Neutrino2Groups.All);   // the existing test path: GGUF skeleton + ApplyNeutrino2
        return Greedy(h.Model, prompt, NewTokens);
    }

    [SkippableFact]
    public void RealWeights_Cpu_GgufFreeLoadGreedyEqualsTheTestHarness()
    {
        var dist = RealDistribution();
        Skip.If(dist is null, "Neutrino-2 distribution not found");
        Skip.IfNot(TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf").Found, "GGUF skeleton (the harness path) not found");
        var (config, tok) = dist!.LoadSkeleton();
        int[] prompt = tok.Encode(Prompt).ToArray();
        int[] want = HarnessGreedy(prompt);

        var res = DeviceModelLoader.LoadNeutrino2(dist, config, "cpu", new ThreadingConfig(0, 0, false, false), _ => { }, _ => { });
        using (res.Model)
        {
            Assert.Equal("cpu", res.ResolvedDevice);
            Assert.True(res.Model.SupportsRuntimeLora, "LoRA/DoRA adapters must load on the GGUF-free path");
            int[] got = Greedy(res.Model, prompt, NewTokens);
            _out.WriteLine($"harness {string.Join(',', want)}  cli-path {string.Join(',', got)}  text: {tok.Decode(got)}");
            Assert.Equal(want, got);
        }
    }

    [SkippableFact]
    public void RealWeights_Vulkan_GgufFreeLoadGreedyEqualsTheTestHarnessBuild()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock");
        var dist = RealDistribution();
        Skip.If(dist is null, "Neutrino-2 distribution not found");
        var (gp, mp, sp) = DotLLM.Tests.Unit.Vulkan.Neutrino2VulkanTests.RequireRunnable();
        _ = (gp, mp, sp);
        var (config, tok) = dist!.LoadSkeleton();
        int[] prompt = tok.Encode(Prompt).ToArray();
        int[] want;
        using (var h = DotLLM.Tests.Unit.Vulkan.Neutrino2VulkanTests.LoadVk(Neutrino2Groups.All))
            want = Greedy(h.Model, prompt, NewTokens);

        var res = DeviceModelLoader.LoadNeutrino2(dist, config, "vulkan", new ThreadingConfig(0, 0, false, false), _ => { }, _ => { });
        using (res.Model)
        {
            Assert.True(res.IsVulkan);
            Assert.True(res.Model.SupportsRuntimeLora, "LoRA/DoRA adapters must load on the GGUF-free path");
            int[] got = Greedy(res.Model, prompt, NewTokens);
            _out.WriteLine($"harness {string.Join(',', want)}  cli-path {string.Join(',', got)}  text: {tok.Decode(got)}");
            Assert.Equal(want, got);
        }
    }

    [Fact]
    public void StopSet_ContainsBothTheSamplingTerminatorAndTheMessageTerminator()
    {
        // The release declares eos 200006 only; the message terminator 200010 must come from the vocabulary.
        var vocab = new Dictionary<string, int> { ["<|content_model_end_sampling|>"] = 200006, ["<|end_message|>"] = 200010 };
        int[] extra = Inkling2StopTokens.Derive([200006], t => vocab.GetValueOrDefault(t, -1));
        Assert.Contains(200010, extra);
        Assert.Contains(200006, extra);
        // Absent from the vocabulary: nothing invented.
        Assert.DoesNotContain(200010, Inkling2StopTokens.Derive([200006], _ => -1));
    }

    // ---- stop-set wiring, weightless (a synthetic Mac header + a synthetic tokenizer.json with <|end_message|> above the BPE vocabulary) ----

    private const int EosA = DotLLM.Tests.Unit.Tokenizers.Hf.HfAddedSpecialTokenTests.VocabEnd + 1;   // generation_config's eos
    private const int EosB = DotLLM.Tests.Unit.Tokenizers.Hf.HfAddedSpecialTokenTests.VocabEnd + 2;   // config.json's eos
    private const int EosC = DotLLM.Tests.Unit.Tokenizers.Hf.HfAddedSpecialTokenTests.VocabEnd + 4;   // the Mac header's eos
    private const int EndMessage = DotLLM.Tests.Unit.Tokenizers.Hf.HfAddedSpecialTokenTests.VocabEnd + 3;

    private Neutrino2Distribution SyntheticStopDist(string? generationConfigEos, string? configEos)
    {
        string dir = Path.Combine(_root, "stop-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string macJson = $"{{\"format\":\"fermion_v51_mac_v1\",\"config\":{{\"eos_token_id\":{EosC}}},\"entries\":[]}}";
        byte[] j = Encoding.UTF8.GetBytes(macJson);
        var b = new byte[16 + j.Length];
        "FV51MAC1"u8.CopyTo(b);
        BitConverter.TryWriteBytes(b.AsSpan(8), (ulong)j.Length);
        j.CopyTo(b, 16);
        File.WriteAllBytes(Path.Combine(dir, "neutrino-2-mac.weights"), b);
        File.WriteAllBytes(Path.Combine(dir, "neutrino-2-server.weights"), [.. "FERMV510"u8.ToArray(), 0, 0, 0, 0]);
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), DotLLM.Tests.Unit.Tokenizers.Hf.HfAddedSpecialTokenTests.Json(
            [(EosA, "<|a|>", true), (EosB, "<|b|>", true), (EndMessage, "<|end_message|>", true), (EosC, "<|c|>", true)]));
        if (generationConfigEos is not null) File.WriteAllText(Path.Combine(dir, "generation_config.json"), $"{{\"eos_token_id\":{generationConfigEos}}}");
        if (configEos is not null) File.WriteAllText(Path.Combine(dir, "config.json"), $"{{\"eos_token_id\":{configEos}}}");
        return new Neutrino2Distribution { Directory = dir, MacPath = Path.Combine(dir, "neutrino-2-mac.weights"), ServerPath = Path.Combine(dir, "neutrino-2-server.weights") };
    }

    private static ITokenizer LoadStopTokenizer(Neutrino2Distribution d)
    {
        using var mac = Neutrino2Weights.Open(d.MacPath);
        return d.LoadTokenizer(mac);
    }

    [Fact]
    public void StopSet_GenerationConfigBeatsConfigJson_BeatsTheMacHeader()
    {
        // generation_config.json > config.json > the Mac header; the first id is the EOS, the rest of the list is extra stops.
        var tok = LoadStopTokenizer(SyntheticStopDist(generationConfigEos: $"[{EosA}, {EosB}]", configEos: EosC.ToString()));
        Assert.Equal(EosA, tok.EosTokenId);
        Assert.Contains(EosB, tok.ExtraEndOfGenerationTokenIds);
        Assert.DoesNotContain(EosC, tok.ExtraEndOfGenerationTokenIds);
        var fromConfig = LoadStopTokenizer(SyntheticStopDist(generationConfigEos: null, configEos: EosB.ToString()));
        Assert.Equal(EosB, fromConfig.EosTokenId);
        var fromMac = LoadStopTokenizer(SyntheticStopDist(null, null));
        Assert.Equal(EosC, fromMac.EosTokenId);
    }

    [Fact]
    public void StopSet_LoadTokenizerAddsTheMessageTerminator_AndNoBos()
    {
        var tok = LoadStopTokenizer(SyntheticStopDist(null, EosB.ToString()));
        Assert.Contains(EndMessage, tok.ExtraEndOfGenerationTokenIds);
        var all = DotLLM.Engine.Samplers.StopConditions.EndOfGenerationTokens.Resolve(tok);
        Assert.Contains(EosB, all);
        Assert.Contains(EndMessage, all);
        Assert.Equal("", tok.DecodeToken(tok.BosTokenId));   // the chat-template factory renders the BOS text through this call
        Assert.Equal(-1, tok.BosTokenId);   // the vocabulary names <|endoftext|>-style tokens in other releases; this one declares no BOS
    }

    private GgufFile TinyTokenizerGguf(string arch)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", arch);
        w.AddString("tokenizer.ggml.model", "gpt2");
        w.AddString("tokenizer.ggml.pre", "dbrx");
        var tokens = new string[64]; var types = new int[64];
        for (int i = 0; i < 64; i++) { tokens[i] = "t" + i; types[i] = 1; }
        tokens[60] = "<|content_model_end_sampling|>"; tokens[61] = "<|end_message|>"; types[60] = types[61] = 3;
        w.AddStringArray("tokenizer.ggml.tokens", tokens);
        w.AddInt32Array("tokenizer.ggml.token_type", types);
        w.AddStringArray("tokenizer.ggml.merges", []);
        w.AddUInt32("tokenizer.ggml.eos_token_id", 60);
        w.AddUInt32("tokenizer.ggml.eot_token_id", 60);
        string path = Path.Combine(_root, Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, w.Build());
        return GgufFile.Open(path);
    }

    [Theory]
    [InlineData("inkling2", true)]
    [InlineData("inkling2_loop", true)]
    [InlineData("llama", false)]    // another architecture whose vocabulary happens to hold the same text must not get the stop
    [InlineData("qwen2", false)]
    public void StopSet_GgufTokenizer_MessageTerminatorOnlyForInkling2(string arch, bool expected)
    {
        using var f = TinyTokenizerGguf(arch);
        var tok = GgufBpeTokenizerFactory.Load(f.Metadata);
        Assert.Equal(expected, tok.ExtraEndOfGenerationTokenIds.Contains(61));
    }

    [SkippableFact]
    public void RealWeights_TokenizerStopSet_HasBothTerminators()
    {
        var dist = RealDistribution();
        Skip.If(dist is null, "Neutrino-2 distribution not found");
        using var mac = Neutrino2Weights.Open(dist!.MacPath);
        var tok = dist.LoadTokenizer(mac);
        var stop = DotLLM.Engine.Samplers.StopConditions.EndOfGenerationTokens.Resolve(tok);
        Assert.Equal([200010], tok.Encode("<|end_message|>"));   // an added token above the BPE vocabulary is still pre-split, not spelled out as characters
        _out.WriteLine($"vocab={tok.VocabSize} extra=[{string.Join(',', tok.ExtraEndOfGenerationTokenIds)}] t200010='{tok.DecodeToken(200010)}'");
        Assert.Contains(200006, stop);
        Assert.Contains(200010, stop);
    }

    /// <summary>Where the synthetic PEFT adapter is written (kept after the test so the CLI / server can be pointed at the same files).</summary>
    internal static string PeftAdapterDir => Path.Combine(Path.GetTempPath(), "dotllm-n2-peft-adapter");

    private const int PeftRank = 8;
    private const float PeftAlpha = 16f;

    /// <summary>q_proj / o_proj factors for layers 6 and 11 (Inkling 2 shapes: hidden 2304, q 3072), PEFT layout: lora_A [r, in], lora_B [out, r].</summary>
    private static (int Layer, string Module, string Site, int In, int Out, float[] A, float[] B)[] PeftFactors()
    {
        var rng = new Random(2511);
        var list = new List<(int, string, string, int, int, float[], float[])>();
        foreach (int l in new[] { 6, 11 })
            foreach (var (mod, site, i, o) in new[] { ("wq_du", "q_proj", 2304, 3072), ("wo_ud", "o_proj", 3072, 2304) })
            {
                float[] a = new float[PeftRank * i], b = new float[o * PeftRank];
                for (int k = 0; k < a.Length; k++) a[k] = ((float)rng.NextDouble() * 2f - 1f) * 0.2f;
                for (int k = 0; k < b.Length; k++) b[k] = ((float)rng.NextDouble() * 2f - 1f) * 0.2f;
                list.Add((l, mod, site, i, o, a, b));
            }
        return [.. list];
    }

    private static string WritePeftAdapter()
    {
        string dir = PeftAdapterDir;
        Directory.CreateDirectory(dir);
        var b = new SafetensorsFixtureBuilder();
        foreach (var (l, mod, _, i, o, a, bb) in PeftFactors())
        {
            b.AddFloat32($"base_model.model.model.llm.layers.{l}.attn.{mod}.lora_A.weight", [PeftRank, i], a);
            b.AddFloat32($"base_model.model.model.llm.layers.{l}.attn.{mod}.lora_B.weight", [o, PeftRank], bb);
        }
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new Dictionary<string, object?>
        {
            ["r"] = PeftRank, ["lora_alpha"] = PeftAlpha, ["target_modules"] = new[] { "wq_du", "wo_ud" }, ["lora_dropout"] = 0.0, ["bias"] = "none", ["use_rslora"] = false, ["use_dora"] = false,
        }));
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static unsafe LoraAdapter InMemoryAdapter()
    {
        var ad = new LoraAdapter("inmem", PeftRank, PeftAlpha, ["q_proj", "o_proj"]);
        foreach (var (l, _, site, i, o, a, b) in PeftFactors())
        {
            nint hb = LoraAdapter.AllocAligned((long)PeftRank * i), ha = LoraAdapter.AllocAligned((long)o * PeftRank);
            a.CopyTo(new Span<float>((void*)hb, a.Length));
            b.CopyTo(new Span<float>((void*)ha, b.Length));
            ad.AddLayerWeights(l, site, new LoraLayerWeights(ha, hb, i, o));
        }
        return ad;
    }

    /// <summary>
    /// #2511: a PEFT adapter file loads on the GGUF-free Vulkan path through the loader the CLI (<c>--lora</c>) and the server (<c>/v1/lora/load</c>) both use
    /// (<see cref="GgufLoraAdapterLoader.LoadAny"/>), changes the output, and equals the same factors built in memory.
    /// </summary>
    [SkippableFact]
    public void RealWeights_Vulkan_PeftAdapterOnGgufFreePath_ChangesOutputAndEqualsInMemoryAdapter()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock");
        var dist = RealDistribution();
        Skip.If(dist is null, "Neutrino-2 distribution not found");
        DotLLM.Tests.Unit.Vulkan.Neutrino2VulkanTests.RequireRunnable();
        var (config, tok) = dist!.LoadSkeleton();
        int[] prompt = tok.Encode(Prompt).ToArray();
        string dir = WritePeftAdapter();
        var res = DeviceModelLoader.LoadNeutrino2(dist, config, "vulkan", new ThreadingConfig(0, 0, false, false), _ => { }, _ => { });
        using (res.Model)
        using (var peft = GgufLoraAdapterLoader.LoadAny("peft", dir, res.Model.Config))
        using (var mem = InMemoryAdapter())
        {
            Assert.NotNull(peft.GetLayerWeights(6, "q_proj"));
            float[] Logits(DotLLM.Core.Lora.ILoraAdapter? a)
            {
                int[] pos = Enumerable.Range(0, prompt.Length).ToArray();
                using var t = res.Model.Forward(prompt, pos, -1, null, a);
                int rows = (int)t.Shape[0], V = res.Model.Config.VocabSize;
                var o = new float[V];
                unsafe { new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * V, V).CopyTo(o); }
                return o;
            }
            float[] none = Logits(null), withPeft = Logits(peft), withMem = Logits(mem);
            double moved = 0, gap = 0;
            for (int i = 0; i < none.Length; i++) { moved = Math.Max(moved, Math.Abs(withPeft[i] - none[i])); gap = Math.Max(gap, Math.Abs(withPeft[i] - withMem[i])); }
            int[] idsNone = Greedy(res.Model, prompt, NewTokens), idsPeft = Greedy(res.Model, prompt, NewTokens, peft), idsMem = Greedy(res.Model, prompt, NewTokens, mem);
            _out.WriteLine($"adapter moves logits by {moved:G4}; peft vs in-memory {gap:G3}; ids none {string.Join(',', idsNone)} peft {string.Join(',', idsPeft)} mem {string.Join(',', idsMem)}; text(peft) {tok.Decode(idsPeft)}; dir {dir}");
            Assert.True(moved > 0.5, $"the adapter barely moves the logits ({moved}): the comparison would be vacuous");
            Assert.True(gap < 1e-3, $"PEFT-loaded and in-memory adapters differ by {gap}");
            Assert.Equal(idsMem, idsPeft);
        }
    }

    [SkippableFact]
    public void RealWeights_ExplicitCuda_WithoutACudaDevice_FailsAndIsNotRunOnTheCpu()
    {
        var dist = RealDistribution();
        Skip.If(dist is null, "Neutrino-2 distribution not found");
        Skip.If(DotLLM.Cuda.CudaDevice.IsAvailable(), "a CUDA device is present: the CUDA load itself is covered by Neutrino2CudaTests (#2510)");
        var (config, _) = dist!.LoadSkeleton();
        Assert.ThrowsAny<Exception>(() => DeviceModelLoader.LoadExactNeutrino2(dist, config, "gpu:0", new ThreadingConfig(0, 0, false, false), _ => { }));
    }
}
