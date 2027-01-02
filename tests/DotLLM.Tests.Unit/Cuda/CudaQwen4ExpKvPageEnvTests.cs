using DotLLM.Cuda.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>#2299 S2: <c>DOTLLM_Q4E_CUDA_KV_PAGE</c> accepts 0 (contiguous) or a power of two in 256..65536 and refuses everything else by name (no GPU needed).</summary>
public sealed class CudaQwen4ExpKvPageEnvTests
{
    [Theory]
    [InlineData(null, 1024)]
    [InlineData("", 1024)]
    [InlineData("0", 0)]
    [InlineData("256", 256)]
    [InlineData("1024", 1024)]
    [InlineData("4096", 4096)]
    [InlineData("65536", 65536)]
    public void Allowed_values_parse(string? value, int expected)
        => Assert.Equal(expected, CudaQwen3MoeHybridTransformerModel.ParseQ4ePageTokens(value));

    [Theory]
    [InlineData("1000")]
    [InlineData("1536")]
    [InlineData("1")]
    [InlineData("2")]
    [InlineData("128")]
    [InlineData("131072")]
    [InlineData("-1024")]
    [InlineData("abc")]
    [InlineData("10.5")]
    [InlineData("99999999999")]
    public void Everything_else_is_refused_and_names_the_variable(string value)
    {
        var ex = Assert.Throws<ArgumentException>(() => CudaQwen3MoeHybridTransformerModel.ParseQ4ePageTokens(value));
        Assert.Contains("DOTLLM_Q4E_CUDA_KV_PAGE", ex.Message);
        Assert.Contains("power of two", ex.Message);
    }
}
