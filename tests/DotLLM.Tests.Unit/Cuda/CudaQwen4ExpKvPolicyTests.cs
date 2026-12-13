using System.Runtime.CompilerServices;
using DotLLM.Cli.Helpers;
using DotLLM.Core.Configuration;
using DotLLM.Cuda.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>#2185: the CUDA Qwen3.5-MoE-hybrid / Qwen4Exp host owns F16 K/V; quantized --cache-type-k/v is refused by name, never ignored. CPU-only.</summary>
public sealed class CudaQwen4ExpKvPolicyTests
{
    [Theory]
    [InlineData(KvCacheDType.Q8_0, KvCacheDType.F32, 0)]
    [InlineData(KvCacheDType.F32, KvCacheDType.Q4_0, 0)]
    [InlineData(KvCacheDType.F32, KvCacheDType.F32, 128)]
    public void UnsupportedKvFlagsRejectedBeforeDeviceAccess(KvCacheDType key, KvCacheDType value, int window)
    {
        var ex = Assert.Throws<NotSupportedException>(() => CudaQwen3MoeHybridTransformerModel.ValidateKvStorage(key, value, window));
        Assert.Contains("Qwen4Exp", ex.Message);
        Assert.Contains("--cache-type-k", ex.Message);
    }

    [Fact]
    public void CliApplyRejectsQuantizedCacheTypeForTheHybridHost()
    {
        var model = (CudaQwen3MoeHybridTransformerModel)RuntimeHelpers.GetUninitializedObject(typeof(CudaQwen3MoeHybridTransformerModel));
        Assert.Equal(KvFlagTarget.OwnCacheUnsupported, KvStorageCli.Classify(model, false));
        Assert.True(KvStorageCli.TryBuild("q8_0", null, null, null, 0, out var quantK, out _));
        Assert.Throws<NotSupportedException>(() => KvStorageCli.Apply(model, quantK));
        Assert.True(KvStorageCli.TryBuild(null, "q4_0", null, null, 0, out var quantV, out _));
        Assert.Throws<NotSupportedException>(() => KvStorageCli.Apply(model, quantV));
        // Full precision (the model's native F16) and no flags are accepted.
        Assert.True(KvStorageCli.TryBuild("f16", "f16", null, null, 0, out var full, out _));
        KvStorageCli.Apply(model, full);
        KvStorageCli.Apply(model, KvStorageRequest.None);
    }
}
