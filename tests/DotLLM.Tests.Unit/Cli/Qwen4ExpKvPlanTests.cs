using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Cli;

/// <summary>Serialises the tests that set <c>DOTLLM_CUDA_QWEN4EXP_KV</c> / <c>DOTLLM_VK_QWEN4EXP_KV</c>: the variables are process-wide.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class Qwen4ExpKvEnvCollection
{
    /// <summary>Collection name.</summary>
    public const string Name = "Qwen4ExpKvEnv";
}

/// <summary>
/// #2309: the load plan and the planner charge the bytes of the format the flag selects (q8_0: 10,880 B/token on CUDA, 11,520 on Vulkan for the released 10 QSA layers x
/// 2 KV heads x head dim 256, against 20,480 for F16), and a flag that was given wins over the legacy environment variables. Pure: no device is touched.
/// Mutants (recorded in the PR): <c>PlannedKvBytes</c> ignores the request (20,480); <c>Q4eKvQ8For</c> lets the environment win; the planner reverts to
/// <c>Q4eKvQ8FromEnvironment()</c>; <c>KvElementBytes(Q8_0)</c> charges 4 bytes.
/// </summary>
[Collection(Qwen4ExpKvEnvCollection.Name)]
public sealed class Qwen4ExpKvPlanTests
{
    private const string CudaEnv = "DOTLLM_CUDA_QWEN4EXP_KV";

    private static readonly ModelConfig Released = new()
    {
        Architecture = Architecture.Qwen4Exp, VocabSize = 100, HiddenSize = 64, IntermediateSize = 64, NumLayers = 40,
        NumAttentionHeads = 4, NumKvHeads = 2, HeadDim = 256, MaxSequenceLength = 4096,
    };

    private static KvCacheConfig Q8 => new(KvCacheDType.Q8_0, KvCacheDType.Q8_0);
    private static KvCacheConfig F16 => new(KvCacheDType.F32, KvCacheDType.F32);   // an explicit f16 flag folds to F32 in KvCacheConfig

    private static T WithEnv<T>(string? value, Func<T> body)
    {
        string? before = Environment.GetEnvironmentVariable(CudaEnv);
        Environment.SetEnvironmentVariable(CudaEnv, value);
        try { return body(); }
        finally { Environment.SetEnvironmentVariable(CudaEnv, before); }
    }

    // ---- CUDA: bytes per token ----

    [Fact]
    public void Cuda_PlannedKvBytes_Q8_0_Is10880_AndF16Is20480()
    {
        Assert.Equal(10_880, CudaQwen3MoeHybridTransformerModel.PlannedKvBytes(Released, 10, 1, Q8, q8: CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(Q8)));
        Assert.Equal(20_480, CudaQwen3MoeHybridTransformerModel.PlannedKvBytes(Released, 10, 1, F16, q8: CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(F16)));
        Assert.Equal(10_880L * 4096, CudaQwen3MoeHybridTransformerModel.PlannedKvBytes(Released, 10, 4096, Q8, q8: true));
    }

    [Fact]
    public void Cuda_Planner_ChargesTheFlag_NotTheEnvironment()
    {
        long Planner(string? env, KvCacheConfig? request) => WithEnv(env, () =>
            CudaQwen3MoeHybridTransformerModel.PlannerKvBytes(Released, 10, 1, new MoeOffloadOptions { KvRequest = request }));
        Assert.Equal(10_880, Planner(null, Q8));           // the flag alone
        Assert.Equal(10_880, Planner("f16", Q8));          // the flag beats a legacy f16
        Assert.Equal(20_480, Planner("q8_0", F16));        // an explicit f16 flag beats a legacy q8_0
        Assert.Equal(20_480, Planner("q8_0", F16));
        Assert.Equal(10_880, Planner("q8_0", null));       // no flag: the legacy variable still plans
        Assert.Equal(20_480, Planner(null, null));
        Assert.Equal(20_480, Planner("banana", F16));      // the flag decides; an invalid legacy value is not even parsed
        // the Qwen3.5-MoE hybrid the class also serves is never charged a qwen4exp format
        long other = WithEnv("q8_0", () => CudaQwen3MoeHybridTransformerModel.PlannerKvBytes(Released with { Architecture = Architecture.Qwen3MoeHybrid }, 10, 1, new MoeOffloadOptions { KvRequest = Q8 }));
        Assert.Equal(20_480, other);
    }

    // ---- CUDA: precedence ----

    [Fact]
    public void Cuda_Q4eKvQ8For_FlagWinsOverTheEnvironment_AndTheEnvironmentStillWorksAlone()
    {
        Assert.True(WithEnv("f16", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(Q8)));
        Assert.True(WithEnv(null, () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(Q8)));
        Assert.False(WithEnv("q8_0", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(F16)));
        Assert.False(WithEnv("q8", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(new KvCacheConfig(KvCacheDType.Q8_0, KvCacheDType.F32))));   // a half-quantized request is never q8 (refused upstream)
        Assert.True(WithEnv("q8_0", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(null)));      // legacy: no flag
        Assert.True(WithEnv("Q8", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(null)));
        Assert.False(WithEnv(null, () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(null)));
        Assert.False(WithEnv("f16", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(null)));
        Assert.False(WithEnv("banana", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(F16)));  // overridden: not parsed
        Assert.Throws<NotSupportedException>(() => WithEnv("banana", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(null)));   // legacy parsing is unchanged
        // a TurboQuant request keeps the environment's initial format (PrepareTurboQuantKv replaces it)
        Assert.True(WithEnv("q8_0", () => CudaQwen3MoeHybridTransformerModel.Q4eKvQ8For(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4))));
    }

    // ---- Vulkan: bytes per token ----

    [Fact]
    public void Vulkan_KvBytesPerToken_Q8_0_Is11520_AndF16Is20480()
    {
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-plan-bytes-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Hd256 with { Layers = 40 }, Q4eQuant.F32));
        try
        {
            using var gguf = GgufFile.Open(path);
            var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
            Assert.Equal(256, cfg.HeadDim);
            Assert.Equal(2, cfg.NumKvHeads);
            Assert.Equal(10, cfg.HybridLayout!.LayerKind.Count(k => k == HybridLayerKind.Attention));
            long kv(VulkanKvStorage s) => Qwen4ExpResidencyPlan.KvBytes(cfg, 1, VulkanQwen4ExpTransformerModel.KvElementBytes(s));
            Assert.Equal(11_520, kv(VulkanKvStorage.Q8_0));
            Assert.Equal(20_480, kv(VulkanKvStorage.F16));
            // the whole per-token figure the plan reserves (K/V + indexer) moves by exactly the K/V difference
            long total(VulkanKvStorage s) => VulkanQwen4ExpTransformerModel.KvBytesPerToken(cfg, s);
            Assert.InRange(Math.Abs((total(VulkanKvStorage.F16) - total(VulkanKvStorage.Q8_0)) - (kv(VulkanKvStorage.F16) - kv(VulkanKvStorage.Q8_0))), 0L, 8L);   // the +1 pooled block amortised over 4096 rounds by < 8 B
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }
}
