using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2239, CPU only: what the CUDA hybrid fixture's router weights look like under BF16 narrowing. The parity test that masks the router to exact BF16 compares two arms that hold identical router values,
/// so bit-identical logits there are expected; the unmasked fixture must change under narrowing, which is what the forced-BF16 arm needs in order to see a difference.
/// </summary>
public sealed class MoeRouterBf16FixtureTests
{
    private readonly ITestOutputHelper _out;
    public MoeRouterBf16FixtureTests(ITestOutputHelper output) { _out = output; }

    private static (int Changed, int Total) CountNarrowed(CudaQwen3MoeHybridParityTests.CudaQwen3MoeHybridFixture f)
    {
        int changed = 0, total = 0;
        foreach (var layer in f.Layers)
        {
            if (layer.Moe is not { } m) continue;
            var g = MemoryMarshal.CreateSpan(ref MemoryMarshal.GetReference(m.Gate), m.Gate.Length);
            foreach (float v in g)
            {
                total++;
                if ((BitConverter.SingleToUInt32Bits(v) & 0xFFFFu) != 0) changed++;   // rounding to BF16 changes any value with a nonzero low half
            }
        }
        return (changed, total);
    }

    [Fact]
    public void UnmaskedFixtureRouter_ChangesUnderBf16Narrowing_MaskedOneDoesNot()
    {
        using var f = CudaQwen3MoeHybridParityTests.CudaQwen3MoeHybridFixture.Build(seed: 23);
        var (changed, total) = CountNarrowed(f);
        _out.WriteLine($"unmasked: {changed} of {total} router weights are not exactly BF16");
        Assert.True(changed > total * 0.9, "the unmasked fixture router should be almost entirely inexact in BF16");
        f.MaskRouterToExactBf16();
        var (changedMasked, _) = CountNarrowed(f);
        _out.WriteLine($"masked: {changedMasked} of {total}");
        Assert.Equal(0, changedMasked);
    }
}
