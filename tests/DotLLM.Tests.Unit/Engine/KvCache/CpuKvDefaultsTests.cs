using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.KvCache;

/// <summary>#978 / #1120: the engine's default CPU KV storage selection (<c>DOTLLM_CPU_KV</c>, explicit CLI texts, model gate).</summary>
public sealed class CpuKvDefaultsTests
{
    private static readonly ModelConfig Llama8B = new()
    {
        VocabSize = 128256, NumLayers = 32, NumAttentionHeads = 32, NumKvHeads = 8, HiddenSize = 4096,
        IntermediateSize = 14336, HeadDim = 128, MaxSequenceLength = 131072, Architecture = Architecture.Llama,
    };

    [Theory]
    [InlineData(null, CpuKvMode.F16)]
    [InlineData("", CpuKvMode.F16)]
    [InlineData("f16", CpuKvMode.F16)]
    [InlineData(" FP16 ", CpuKvMode.F16)]
    [InlineData("f32", CpuKvMode.F32)]
    [InlineData("fp32", CpuKvMode.F32)]
    [InlineData("q8_0", CpuKvMode.Q8_0)]
    [InlineData("Q8", CpuKvMode.Q8_0)]
    public void Parse_Table(string? text, CpuKvMode expected)
    {
        Assert.Equal(expected, CpuKvDefaults.Parse(text));
        Assert.True(CpuKvDefaults.TryParse(text, out var mode, out var error));
        Assert.Equal(expected, mode);
        Assert.Null(error);
    }

    [Theory]
    [InlineData("q4_0")]
    [InlineData("bf16")]
    [InlineData("f61")]
    public void Parse_RejectsUnknownNames_AndTryParseReportsThem(string text)
    {
        Assert.Throws<ArgumentException>(() => CpuKvDefaults.Parse(text));
        Assert.False(CpuKvDefaults.TryParse(text, out var mode, out var error));
        Assert.Equal(CpuKvMode.F16, mode);
        Assert.Contains(text, error);
    }

    [Theory]
    [InlineData(null, null, false, CpuKvMode.F16)]
    [InlineData("f16", null, true, CpuKvMode.F16)]
    [InlineData(null, "f32", true, CpuKvMode.F32)]
    [InlineData("f32", "f32", true, CpuKvMode.F32)]
    [InlineData("f16", "f32", false, CpuKvMode.F16)]   // mismatched sides: not a simple-cache request
    [InlineData("q8_0", "q8_0", false, CpuKvMode.F16)] // quantized: the quantized-cache path
    [InlineData("q8_0", null, false, CpuKvMode.F16)]
    public void TryFromExplicitTexts_Table(string? k, string? v, bool expectHit, CpuKvMode expected)
    {
        Assert.Equal(expectHit, CpuKvDefaults.TryFromExplicitTexts(k, v, out var mode));
        Assert.Equal(expected, mode);
    }

    [Fact]
    public void Create_F16Model_GetsF16Rows_F32Model_GetsF32Rows()
    {
        var geom = KvGeometry.FromConfig(Llama8B);
        using var f16 = CpuKvDefaults.Create(new StubModel(Llama8B, f16Kv: true), geom, 16, CpuKvMode.F16);
        using var f32 = CpuKvDefaults.Create(new StubModel(Llama8B, f16Kv: false), geom, 16, CpuKvMode.F16);
        Assert.Equal(DType.Float16, Assert.IsType<SimpleKvCache>(f16).ElementType);
        Assert.Equal(DType.Float32, Assert.IsType<SimpleKvCache>(f32).ElementType);
        Assert.Equal(CpuKvMode.F32, CpuKvDefaults.Effective(new StubModel(Llama8B, f16Kv: false), CpuKvMode.F16));
        Assert.Equal(CpuKvMode.F16, CpuKvDefaults.Effective(new StubModel(Llama8B, f16Kv: true), CpuKvMode.F16));
    }

    [Fact]
    public void Create_ExplicitF32_AndQ8_0()
    {
        var geom = KvGeometry.FromConfig(Llama8B);
        var model = new StubModel(Llama8B, f16Kv: true);
        using var f32 = CpuKvDefaults.Create(model, geom, 16, CpuKvMode.F32);
        Assert.Equal(DType.Float32, Assert.IsType<SimpleKvCache>(f32).ElementType);
        using var q8 = CpuKvDefaults.Create(model, geom, 16, CpuKvMode.Q8_0);
        var quant = Assert.IsType<QuantizedKvCache>(q8);
        Assert.Equal(KvCacheDType.Q8_0, quant.KeyDType);
        Assert.Equal(KvCacheDType.Q8_0, quant.ValueDType);
        Assert.Equal(0, quant.WindowCapacity);
    }

    [Fact]
    public void BytesPerToken_Llama8B()
    {
        var geom = KvGeometry.FromConfig(Llama8B);
        Assert.Equal(256 * 1024, CpuKvDefaults.BytesPerToken(geom, CpuKvMode.F32));   // 32 x 8 x 128 x 2 (K,V) x 4 B
        Assert.Equal(128 * 1024, CpuKvDefaults.BytesPerToken(geom, CpuKvMode.F16));
        Assert.Equal(68 * 1024, CpuKvDefaults.BytesPerToken(geom, CpuKvMode.Q8_0));   // 65536 elems / 32 x 34 B
        // The allocation matches the per-token figure.
        using var f16 = CpuKvDefaults.Create(new StubModel(Llama8B, f16Kv: true), geom, 100, CpuKvMode.F16);
        Assert.Equal(100L * 128 * 1024, ((SimpleKvCache)f16).AllocatedBytes);
    }

    private sealed class StubModel(ModelConfig config, bool f16Kv) : IModel
    {
        public ModelConfig Config => config;
        public long ComputeMemoryBytes => 0;
        public bool SupportsF16KvCache => f16Kv;
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache) => throw new NotSupportedException();
        public void Dispose() { }
    }
}
