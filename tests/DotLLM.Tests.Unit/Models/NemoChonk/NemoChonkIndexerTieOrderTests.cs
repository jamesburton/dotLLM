using DotLLM.Cpu.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// The CPU lightning-indexer tie order (D3 of the #2464 review): keys above the k-th largest score are kept, then keys scoring exactly the k-th largest
/// are taken in ascending position. This is dotLLM's documented choice - llama.cpp's <c>ggml_top_k</c> is an unstable <c>std::partial_sort</c>, so it has
/// no order among equal scores to be in parity with. The CPU host is the reference of the Vulkan greedy tests, so its rule needs its own guard: random
/// weights never produce bit-identical scores, hence the built inputs. Each fixture's expected list differs from the descending-tie list, and the
/// <see cref="NemoChonkKernelMutant.IndexerTieDescending"/> mutant is shown to produce that other list on the same inputs.
/// </summary>
public sealed unsafe class NemoChonkIndexerTieOrderTests
{
    private readonly ITestOutputHelper _out;
    public NemoChonkIndexerTieOrderTests(ITestOutputHelper output) => _out = output;

    /// <summary>One row at position <c>visible - 1</c>: the selected positions.</summary>
    private static int[] Select(float[] q, float[] w, (float X, float Y)[] keyXy, int heads, int topK, NemoChonkKernelMutant mutant)
    {
        const int dim = 2;
        int visible = keyXy.Length;
        var keys = new Half[visible * dim];
        for (int j = 0; j < visible; j++) { keys[j * dim] = (Half)keyXy[j].X; keys[j * dim + 1] = (Half)keyXy[j].Y; }
        var sel = new int[topK];
        int count = -1;
        var before = NemoChonkOps.Mutant;
        NemoChonkOps.Mutant = mutant;
        try
        {
            fixed (float* qp = q, wp = w)
            fixed (Half* kp = keys)
            fixed (int* sp = sel)
                NemoChonkOps.IndexerSelect(qp, wp, kp, start: visible - 1, t: 1, heads, dim, topK, sp, &count, pool: null);
        }
        finally { NemoChonkOps.Mutant = before; }
        Assert.Equal(topK, count);
        return sel;
    }

    /// <summary>
    /// The Vulkan kernel test's fixture (<c>NemoChonkVulkanKernelTests.IndexerSelect_TiesTakeAscendingPositions_AndTheTieMutantFails</c>): 16 keys, top 4,
    /// one key above the threshold (position 3) and four exactly at it (1, 6, 10, 12). Same expected lists, so CPU selection == Vulkan selection here.
    /// </summary>
    [Fact]
    public void TiesAtTheThreshold_TakeAscendingPositions_AndTheDescendingMutantDiffers()
    {
        var keys = Enumerable.Repeat((1f, 0f), 16).ToArray();
        keys[3] = (9f, 0f);
        keys[1] = keys[6] = keys[10] = keys[12] = (5f, 0f);
        int[] clean = Select([1f, 0f], [1f], keys, heads: 1, topK: 4, NemoChonkKernelMutant.None);
        int[] mutant = Select([1f, 0f], [1f], keys, heads: 1, topK: 4, NemoChonkKernelMutant.IndexerTieDescending);
        _out.WriteLine($"clean [{string.Join(", ", clean)}]; descending-tie mutant [{string.Join(", ", mutant)}]");
        Assert.Equal(new[] { 1, 3, 6, 10 }, clean);
        Assert.Equal(new[] { 3, 6, 10, 12 }, mutant);
    }

    /// <summary>
    /// The structural tie: signed head weights (+1, -1) put the exact-zero class between the positive and the negative scores, and the k-th score is 0.
    /// Head 0 reads x, head 1 reads y: score = relu(x) - relu(y). 12 keys, top 5: two positive (positions 4, 9), five exactly zero (0, 2, 5, 7, 10 - both
    /// heads clamped by the relu, or, at 7, equal and cancelling), five negative. Expected: both positives, then the first three zeros by position, no negative.
    /// Without the relu the "zeros" at 0, 2, 5, 10 would stop being zeros, so this also pins the clamp.
    /// </summary>
    [Fact]
    public void ZeroThreshold_WithSignedHeads_TakesPositivesThenZerosAscending_NoNegatives()
    {
        (float, float)[] keys =
        [
            (-1f, -2f),   // 0: zero (both clamped)
            (-1f, 3f),    // 1: negative
            (0f, -4f),    // 2: zero
            (1f, 2f),     // 3: negative (1 - 2)
            (4f, -1f),    // 4: positive
            (-3f, 0f),    // 5: zero
            (0f, 1f),     // 6: negative
            (2f, 2f),     // 7: zero (2 - 2, exact)
            (-2f, 5f),    // 8: negative
            (3f, 1f),     // 9: positive (3 - 1)
            (-5f, -5f),   // 10: zero
            (1f, 6f),     // 11: negative
        ];
        float[] q = [1f, 0f, 0f, 1f];   // head 0 = x, head 1 = y
        float[] w = [1f, -1f];
        int[] clean = Select(q, w, keys, heads: 2, topK: 5, NemoChonkKernelMutant.None);
        int[] mutant = Select(q, w, keys, heads: 2, topK: 5, NemoChonkKernelMutant.IndexerTieDescending);
        _out.WriteLine($"clean [{string.Join(", ", clean)}]; descending-tie mutant [{string.Join(", ", mutant)}]");
        Assert.Equal(new[] { 0, 2, 4, 5, 9 }, clean);
        Assert.Equal(new[] { 4, 5, 7, 9, 10 }, mutant);
    }
}
