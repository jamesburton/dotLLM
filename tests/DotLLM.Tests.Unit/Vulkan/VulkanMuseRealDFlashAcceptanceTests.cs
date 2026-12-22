using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Core.Models;
using DotLLM.Cpu.Threading;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Opt-in real-model gate (#2430): the DFlash-2 drafter's accepted tokens per round on Vulkan must be within 10% of the CPU host's, at the same K, on four prompts. It
/// exists because the synthetic fixtures could not see a Vulkan host that never injected its verify rows (acceptance collapsed to about one token per round while greedy
/// text stayed identical). Needs the 15.7 GB Muse Glimmer 1.5 INT4 GGUF and its drafter: <c>DOTLLM_MUSE_REAL_DFLASH=1</c>, <c>DOTLLM_MUSE_GLIMMER_GGUF</c>,
/// <c>DOTLLM_MUSE_DFLASH_GGUF</c>. Holds the GPU lock AND the CPU lock while it runs (a real-model CPU job).
/// </summary>
[Trait("Category", "GPU")]
public sealed class VulkanMuseRealDFlashAcceptanceTests
{
    private const int K = 8, NewTokens = 64;
    private static readonly string[] Prompts =
    [
        "Write a Python function that returns the n-th Fibonacci number, with a short docstring.",
        "Explain in three sentences why the sky is blue.",
        "List the planets of the solar system in order from the sun, one per line.",
        "Translate to French: The quick brown fox jumps over the lazy dog.",
    ];

    private readonly ITestOutputHelper _out;
    public VulkanMuseRealDFlashAcceptanceTests(ITestOutputHelper output) => _out = output;

    private static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        return dir;
    }

    /// <summary>Tokens committed per speculative round over <see cref="NewTokens"/> new tokens (K = 8, gate off), and the generated ids.</summary>
    private static (double TokensPerRound, List<int> Ids) Run(IModel model, ModelConfig config, IKvCache kv, int[] prompt)
    {
        model.TrySetAllRowLogitsLimit(16);
        using var mtp = model.CreateMtpState()!;
        var ids = new List<int>(prompt);
        using (var l = model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv, adapter: null, mtp))
            ids.Add(DotLLM.Tests.Unit.Models.MuseGlimmerDFlashKit.ArgMaxLast(l, config.VocabSize));
        var decoder = new MtpSpeculativeDecoder(greedy: true);
        var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
        var outBuf = new int[17];
        int rounds = 0;
        while (ids.Count < prompt.Length + NewTokens)
        {
            var r = decoder.DraftAndVerify(model, kv, mtp, pipeline, ids, null, ids.Count - 1, config.VocabSize, K, outBuf, allowZeroDraft: false, adapter: null);
            for (int i = 0; i < r.AcceptedCount; i++) ids.Add(outBuf[i]);
            rounds++;
        }
        return ((ids.Count - prompt.Length - 1) / (double)rounds, ids);
    }

    [SkippableFact]
    public void VulkanAcceptanceIsWithinTenPercentOfCpu_RealModel()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_MUSE_REAL_DFLASH") == "1", "opt-in: set DOTLLM_MUSE_REAL_DFLASH=1 (and the two GGUF paths) while holding the GPU and CPU locks");
        string? trunk = TestModelSizeCap.EnvPath("DOTLLM_MUSE_GLIMMER_GGUF"), drafter = TestModelSizeCap.EnvPath("DOTLLM_MUSE_DFLASH_GGUF");
        Skip.If(trunk is null || drafter is null || !File.Exists(trunk) || !File.Exists(drafter), "DOTLLM_MUSE_GLIMMER_GGUF / DOTLLM_MUSE_DFLASH_GGUF not set or missing");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available");

        var gguf = GgufFile.Open(trunk!);
        var tokenizer = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        int[][] prompts = Prompts.Select(p => new[] { tokenizer.BosTokenId }.Concat(tokenizer.Encode(p)).ToArray()).ToArray();

        var vk = new double[Prompts.Length]; var cpu = new double[Prompts.Length];
        using (var model = VulkanTransformerModel.LoadFromGguf(gguf, config, SpvDir()))
        {
            ((IDFlashDraftAttachable)model).AttachDFlashDrafter(drafter!);
            for (int i = 0; i < prompts.Length; i++)
            {
                using var kv = model.CreateKvCache(prompts[i].Length + NewTokens + 32);
                vk[i] = Run(model, config, kv, prompts[i]).TokensPerRound;
            }
        }
        var (cpuModel, cpuGguf, cpuConfig) = ModelLoader.LoadFromGguf(trunk!, ThreadingConfig.Auto);
        using (cpuGguf)
        using (cpuModel)
        {
            ((IDFlashDraftAttachable)cpuModel).AttachDFlashDrafter(drafter!);
            for (int i = 0; i < prompts.Length; i++)
            {
                using var kv = new SimpleKvCache(KvGeometry.FromConfig(cpuConfig), prompts[i].Length + NewTokens + 32);
                cpu[i] = Run(cpuModel, cpuConfig, kv, prompts[i]).TokensPerRound;
            }
        }
        for (int i = 0; i < Prompts.Length; i++)
            _out.WriteLine($"prompt {i + 1}: Vulkan {vk[i]:F2} tokens/round, CPU {cpu[i]:F2} (K={K})");
        for (int i = 0; i < Prompts.Length; i++)
            Assert.True(vk[i] >= cpu[i] * 0.9 - 0.05, $"prompt {i + 1}: Vulkan accepts {vk[i]:F2} tokens/round against the CPU's {cpu[i]:F2}: the Vulkan host feeds the drafter a worse context");
    }
}
