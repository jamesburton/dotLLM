using Xunit;
using DotLLM.Cli.Benchmarking;
using DotLLM.Cli.Commands;

namespace DotLLM.Tests.Unit.Cli;

/// <summary>#2348: the random-ids prompt reproduces llama-bench's <c>std::rand() % n_vocab</c> stream on the Windows C runtime.</summary>
public sealed class LlamaBenchRandomIdsTests
{
    // Oracle: a C program (MinGW/UCRT, the same rand() as MSVC) printing the first 8 draws and draws 1000..1004 of an unseeded rand().
    private static readonly int[] First8 = [41, 18467, 6334, 26500, 19169, 15724, 11478, 29358];
    private static readonly int[] Draws1000 = [26667, 1528, 26679, 7864, 29421];

    [Fact]
    public void Rand_MatchesCompiledCRuntime_AtStartAndAfterAThousandDraws()
    {
        var g = new LlamaBenchRandomIds(vocabSize: 40000, bosTokenId: -1);
        for (int i = 0; i < 1005; i++)
        {
            int v = g.Rand();
            if (i < 8) Assert.Equal(First8[i], v);
            if (i >= 1000) Assert.Equal(Draws1000[i - 1000], v);
        }
    }

    [Fact]
    public void NextPrompt_AppliesModuloOfTheVocabulary()
    {
        // 18467 % 1000 = 467: a wrong modulus (or none) differs, as does a vocabulary above 32768 (ids stay below 32768).
        Assert.Equal([41, 467, 334, 500, 169, 724, 478, 358], new LlamaBenchRandomIds(1000, -1).NextPrompt(8));
        Assert.Equal(First8, new LlamaBenchRandomIds(248320, -1).NextPrompt(8));
    }

    [Fact]
    public void NextPrompt_BosTakesTheFirstSlotWithoutConsumingADraw()
    {
        // llama-bench: tokens[0] = add_bos ? bos : rand(), so the BOS case leaves the stream at draw 0 for token 1.
        int[] p = new LlamaBenchRandomIds(248320, bosTokenId: 7).NextPrompt(4);
        Assert.Equal([7, 41, 18467, 6334], p);
    }

    [Fact]
    public void NextPrompt_StreamRunsOnAcrossPrompts_AsWarmupThenReps()
    {
        var g = new LlamaBenchRandomIds(248320, bosTokenId: 7);
        int[] warm = g.NextPrompt(3);   // draws 0,1
        int[] rep1 = g.NextPrompt(3);   // draws 2,3 (BOS again, no draw)
        Assert.Equal([7, 41, 18467], warm);
        Assert.Equal([7, 6334, 26500], rep1);
    }

    [Fact]
    public void Settings_RandomIdsWithDepth_IsRejected_AndDefaultIsOff()
    {
        Assert.False(new BenchCommand.Settings().RandomIds);
        Assert.True(new BenchCommand.Settings { Model = "m", RandomIds = true }.Validate().Successful);
        Assert.False(new BenchCommand.Settings { Model = "m", RandomIds = true, Depth = 8 }.Validate().Successful);
        Assert.False(new BenchCommand.Settings { Model = "m", RandomIds = true, DepthList = "0,8" }.Validate().Successful);
    }
}
