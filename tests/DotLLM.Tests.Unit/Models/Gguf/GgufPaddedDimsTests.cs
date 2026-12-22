using Xunit;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.Gguf;

/// <summary>
/// Some GGUF writers emit every tensor with n_dims=4 and trailing 1s (e.g. <c>[2688, 1856, 128, 1]</c>).
/// ggml treats dims beyond ggml_n_dims as 1, so the parser drops trailing unit dims from that padded form only;
/// a tensor declared below n_dims=4 keeps its rank (rank-1 LoRA factors are [K,1]).
/// </summary>
public class GgufPaddedDimsTests
{
    private static List<GgufTensorDescriptor> Parse(GgufTestData data)
    {
        using var stream = new MemoryStream(data.Build());
        using var reader = new BinaryReader(stream);
        var header = GgufReader.ReadHeader(reader);
        _ = GgufReader.ReadMetadata(reader, header);
        return GgufReader.ReadTensorInfos(reader, header);
    }

    [Fact]
    public void TrailingUnitDims_AreDropped()
    {
        var data = new GgufTestData(version: 3)
            .AddTensor("w2d", [8, 4, 1, 1], 0, new byte[8 * 4 * 4])
            .AddTensor("exps", [6, 5, 3, 1], 0, new byte[6 * 5 * 3 * 4])
            .AddTensor("norm", [7, 1, 1, 1], 0, new byte[7 * 4])
            .AddTensor("scalar", [1, 1, 1, 1], 0, new byte[4])
            .AddTensor("ssm_a", [1, 64, 1, 1], 0, new byte[64 * 4]);
        var t = Parse(data);

        Assert.Equal([8, 4], t[0].Shape.Dimensions);
        Assert.Equal([6, 5, 3], t[1].Shape.Dimensions);
        Assert.Equal([7], t[2].Shape.Dimensions);
        Assert.Equal([1], t[3].Shape.Dimensions);
        Assert.Equal([1, 64], t[4].Shape.Dimensions); // leading 1 is real, only trailing dropped
        Assert.Equal(3, t[1].Shape.Rank);
        Assert.Equal(6 * 5 * 3, t[1].Shape.ElementCount);
    }

    [Fact]
    public void CanonicalDims_AreUnchanged()
    {
        var t = Parse(new GgufTestData(version: 3)
            .AddTensor("a", [4, 3], 0, new byte[48])
            .AddTensor("b", [5], 0, new byte[20])
            .AddTensor("lora_a_rank1", [6, 1], 0, new byte[24])
            .AddTensor("shexp_gate", [64, 1], 0, new byte[256])
            .AddTensor("three_d", [4, 2, 1], 0, new byte[32]));
        Assert.Equal([4, 3], t[0].Shape.Dimensions);
        Assert.Equal([5], t[1].Shape.Dimensions);
        // gguf-py writes these 2-D/3-D tensors with a real unit last dim; loaders check them at the declared rank.
        Assert.Equal([6, 1], t[2].Shape.Dimensions);
        Assert.Equal([64, 1], t[3].Shape.Dimensions);
        Assert.Equal([4, 2, 1], t[4].Shape.Dimensions);
    }
}
