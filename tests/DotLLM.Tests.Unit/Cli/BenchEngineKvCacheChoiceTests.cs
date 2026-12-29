using DotLLM.Cli.Helpers;
using DotLLM.Core.Configuration;
using DotLLM.Server;
using Xunit;

namespace DotLLM.Tests.Unit.Cli;

/// <summary>#2428: bench builds the engine's CPU quantized cache only for qwen4exp + cpu + a q8_0/q4_0 request (4f7fc14f9 made it unconditional).</summary>
public sealed class BenchEngineKvCacheChoiceTests
{
    private static KvCacheConfig Kv(string k, string v) => TurboQuantKv.Parse(k, v, 0, out _);

    [Theory]
    [InlineData(Architecture.Qwen4Exp, "cpu", "q8_0", true)]
    [InlineData(Architecture.Qwen4Exp, "cpu", "q4_0", true)]
    [InlineData(Architecture.Qwen4Exp, "cpu", "f16", false)]
    [InlineData(Architecture.Qwen4Exp, "vulkan", "q8_0", false)]
    [InlineData(Architecture.Qwen4Exp, "cuda", "q8_0", false)]
    [InlineData(Architecture.Llama, "cpu", "q8_0", false)]
    [InlineData(Architecture.MuseGlimmer, "cuda", "q8_0", false)]
    public void EngineCacheOnlyForQwen4ExpCpuQuantized(Architecture arch, string backend, string type, bool expected)
        => Assert.Equal(expected, KvStorageCli.UsesEngineQuantizedCache(arch, backend, Kv(type, type)));
}
