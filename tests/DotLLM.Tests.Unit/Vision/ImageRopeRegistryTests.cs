using DotLLM.Core.Vision;
using Xunit;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>Slot-scoped rope bookkeeping shared by the CPU, Vulkan and CUDA Qwen3.5 models (issue #2073).</summary>
public sealed class ImageRopeRegistryTests
{
    private static ImageSpan Span(int start, int gw, int gh) => new(start, new ImageEmbeddings(gw, gh, 4, "h"));

    private static int[] Logical(ImageRopeRegistry r, object key, params int[] slots)
    {
        var l = new int[slots.Length];
        return r.TryLogicalPositions(key, slots, l) ? l : slots;
    }

    [Fact]
    public void TextAfterTheImage_IsShiftedByItsDelta_TextBeforeIsNot()
    {
        var r = new ImageRopeRegistry(); var k = new object();
        r.Register(k, [Span(4, 3, 2)]);                              // slots 4..9, 6 tokens, delta 3
        Assert.Equal(3, r.DeltaFor(k));
        Assert.Equal([10 - 3, 11 - 3, 12 - 3], Logical(r, k, 10, 11, 12));
    }

    [Fact]
    public void RollbackBelowTheImage_DropsTheDelta_WhereASequenceWideDeltaWouldNot()
    {
        var r = new ImageRopeRegistry(); var k = new object();
        r.Register(k, [Span(4, 3, 2)]);
        // the cache was rolled back to slot 3 and text continues there: the image is gone, slot 3 keeps its own position
        Assert.Equal([3, 4, 5], Logical(r, k, 3, 4, 5));
        Assert.Equal(0, r.DeltaFor(k));
        // and later slots no longer shift either
        Assert.Equal([10, 11], Logical(r, k, 10, 11));
    }

    [Fact]
    public void RestartAtSlotZero_DropsEveryImage()
    {
        var r = new ImageRopeRegistry(); var k = new object();
        r.Register(k, [Span(4, 3, 2), Span(20, 2, 2)]);
        Assert.Equal([0, 1], Logical(r, k, 0, 1));
        Assert.Equal(0, r.DeltaFor(k));
    }

    [Fact]
    public void RollbackBetweenTwoImages_KeepsOnlyTheFirst()
    {
        var r = new ImageRopeRegistry(); var k = new object();
        r.Register(k, [Span(4, 3, 2), Span(20, 2, 2)]);            // deltas 3 and 2
        Assert.Equal(5, r.DeltaFor(k));
        Assert.Equal([15 - 3, 16 - 3], Logical(r, k, 15, 16));      // continuation after the first image only
        Assert.Equal(3, r.DeltaFor(k));                             // the second image was dropped
        Assert.Equal([22 - 3], Logical(r, k, 22));
    }

    [Fact]
    public void AForwardInsideAnImage_IsRefused()
    {
        var r = new ImageRopeRegistry(); var k = new object();
        r.Register(k, [Span(4, 3, 2)]);
        Assert.Throws<InvalidOperationException>(() => Logical(r, k, 6, 7));
    }

    [Fact]
    public void AForwardStartingAtTheImagesFirstSlot_DropsIt()
    {
        // The image starts at slot 4: a forward whose first slot IS 4 (a rollback to the start of the image) no longer has it. Kills `Start < first` becoming `Start <= first`.
        var r = new ImageRopeRegistry(); var k = new object();
        r.Register(k, [Span(4, 3, 2)]);
        Assert.Equal([4, 5], Logical(r, k, 4, 5));
        Assert.Equal(0, r.DeltaFor(k));
    }

    [Fact]
    public void PeekLogicalPositions_ChangesNothing()
    {
        var r = new ImageRopeRegistry(); var k = new object();
        r.Register(k, [Span(4, 3, 2)]);
        var l = new int[2];
        Assert.False(r.PeekLogicalPositions(k, [3, 4], l));          // would drop the image (rollback below it) ...
        Assert.Equal(3, r.DeltaFor(k));                               // ... but the query did not
        Assert.True(r.PeekLogicalPositions(k, [10, 11], l));
        Assert.Equal([7, 8], l);
        Assert.Equal(3, r.DeltaFor(k));
    }

    [Fact]
    public void ARefusedForward_LeavesTheRegistryAsItWas()
    {
        var r = new ImageRopeRegistry(); var k = new object();
        r.Register(k, [Span(4, 3, 2), Span(20, 2, 2)]);
        // slots 12 (before the second image: it is dropped) and 6 (inside the first): the whole forward is refused, nothing may be truncated by it
        Assert.Throws<InvalidOperationException>(() => r.TryLogicalPositions(k, [6, 12], new int[2]));
        Assert.Equal(5, r.DeltaFor(k));
    }

    [Fact]
    public void SequencesAreIndependent()
    {
        var r = new ImageRopeRegistry(); object a = new(), b = new();
        r.Register(a, [Span(4, 3, 2)]);
        Assert.Equal([12], Logical(r, b, 12));
        Assert.Equal([12 - 3], Logical(r, a, 12));
    }
}
