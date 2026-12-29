using DotLLM.Models.Neutrino2;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>Metadata-sized views of untrusted Neutrino-2 containers must fit the entries' byte counts (#2498 review item 4).</summary>
public sealed class Neutrino2ValidateTests
{
    [Fact]
    public void EoraRank_AcceptsConsistentShapes()
        => Assert.Equal(16, Neutrino2Validate.EoraRank("p", aBytes: 2L * 64 * 16, bBytes: 2L * 16 * 32, outDim: 64, inDim: 32));

    [Theory]
    [InlineData(2L * 64 * 16 + 2, 2L * 16 * 32)]   // non-integral rank
    [InlineData(2L * 64 * 16, 2L * 16 * 32 - 2)]   // B shorter than rank × in
    [InlineData(2L * 64 * 16, 2L * 17 * 32)]       // B longer (a different rank)
    [InlineData(0L, 0L)]
    public void EoraRank_RejectsInconsistentShapes(long aBytes, long bBytes)
        => Assert.Throws<InvalidDataException>(() => Neutrino2Validate.EoraRank("p", aBytes, bBytes, 64, 32));

    [Fact]
    public void InvertPermutation_InvertsAndRejectsNonPermutations()
    {
        Assert.Equal([2, 0, 1], Neutrino2Validate.InvertPermutation([1u, 2u, 0u], 3));
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.InvertPermutation([1u, 1u, 0u], 3));   // duplicate
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.InvertPermutation([1u, 3u, 0u], 3));   // out of range
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.InvertPermutation([1u, 0u], 3));       // short
    }

    [Fact]
    public void TokenRows_RejectsRowsOutsideTheirTier()
    {
        long[] rows = [2, 1, 3, 1];
        Neutrino2Validate.TokenRows([0, 0, 1, 2, 3], [0u, 1u, 0u, 2u, 0u], 5, rows);
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.TokenRows([0, 0, 1, 2, 3], [0u, 2u, 0u, 2u, 0u], 5, rows)); // q4 row 2 of 2
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.TokenRows([0, 0, 1, 2, 3], [0u, 1u, 0u, 2u, 1u], 5, rows)); // t0 row 1 of 1
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.TokenRows([0, 0, 1, 2, 4], [0u, 1u, 0u, 2u, 0u], 5, rows)); // tier 4
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.TokenRows([0, 0, 1, 2], [0u, 1u, 0u, 2u], 5, rows));       // short
    }

    [Fact]
    public void F32Range_BoundsTheView()
    {
        Assert.Equal(10, Neutrino2Validate.F32Range("x", 40, 0, null));
        Assert.Equal(4, Neutrino2Validate.F32Range("x", 40, 6, 4));
        Assert.Equal(4, Neutrino2Validate.F32Range("x", 40, 6, null));
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.F32Range("x", 40, 6, 5));
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.F32Range("x", 40, 11, null));
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.F32Range("x", 40, -1, 2));
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.F32Range("x", 40, long.MaxValue / 2, 1));
    }

    [Fact]
    public void Bytes_RequiresExactSize()
    {
        Neutrino2Validate.Bytes("t3_al", 10, 10);
        Assert.Throws<InvalidDataException>(() => Neutrino2Validate.Bytes("t3_al", 8, 10));
    }
}
