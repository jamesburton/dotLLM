using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>Sets <c>DOTLLM_LORA_TMP</c> for the duration of a test and restores it (call it only from tests in <see cref="CudaCollection"/>, which run serially).</summary>
internal sealed class LoraTmpEnvScope : IDisposable
{
    private readonly string? _old = Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP");
    public LoraTmpEnvScope(string? value) => Environment.SetEnvironmentVariable("DOTLLM_LORA_TMP", value);
    public void Dispose() => Environment.SetEnvironmentVariable("DOTLLM_LORA_TMP", _old);
}

/// <summary>
/// #2228: the q8_0 stage-1 LoRA tmp (<c>DOTLLM_LORA_TMP=q8_0</c>) is scoped to the Qwen4-Exp host. Every other host that shares <see cref="CudaMoeLoraHook"/>, and the hosts that parse the
/// variable on their own (dense hybrid, MLA, Gemma 4), ignore it with a one-time warning: BF16, never a throw, never a silent q8_0. These are the no-GPU parts (the parser, the byte
/// accounting); the per-host arms live in each host's LoRA test class (<c>Env_Q8_0_...</c>). Mutants: <c>allowQ8</c> always true fails <see cref="Q8Env_IsIgnoredWithoutAllow"/>; the q8_0 arm of
/// <see cref="CudaMoeLoraHook.TmpBytesFor(int, int, CudaMoeLoraHook.TmpStorage)"/> removed fails <see cref="TmpBytesFor_Q8_0_IsInt8PerRankPlusAnF16ScalePer32Ranks"/>.
/// </summary>
public sealed class CudaMoeLoraTmpScopeTests
{
    [Theory]
    [InlineData(null, false)]
    [InlineData("", false)]
    [InlineData("bf16", false)]
    [InlineData("BF16", true)]
    [InlineData("f32", true)]
    public void ParseTmpEnv_KnownValues(string? v, bool allowQ8)
    {
        var want = v is not null && v.Equals("f32", StringComparison.OrdinalIgnoreCase) ? CudaMoeLoraHook.TmpStorage.F32 : CudaMoeLoraHook.TmpStorage.Bf16;
        Assert.Equal(want, CudaMoeLoraHook.ParseTmpEnv(v, allowQ8));
    }

    [Fact]
    public void Q8Env_IsHonouredWithAllow_AndIgnoredWithoutIt()
    {
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Q8_0, CudaMoeLoraHook.ParseTmpEnv("q8_0", allowQ8: true));
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Q8_0, CudaMoeLoraHook.ParseTmpEnv("Q8_0", allowQ8: true));
        Q8Env_IsIgnoredWithoutAllow();
    }

    [Fact]
    public void Q8Env_IsIgnoredWithoutAllow()
    {
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Bf16, CudaMoeLoraHook.ParseTmpEnv("q8_0", allowQ8: false));
        Assert.Equal(1, CudaMoeLoraHook.Q8IgnoredWarnings);   // warned (a once-per-process flag)
    }

    [Theory]
    [InlineData("fp32")]
    [InlineData("f16")]
    [InlineData("q8")]
    [InlineData("0")]
    public void Typos_StillThrow_AtParseTime_OnEveryHost(string v)
    {
        Assert.Throws<ArgumentException>(() => CudaMoeLoraHook.ParseTmpEnv(v, allowQ8: true));
        Assert.Throws<ArgumentException>(() => CudaMoeLoraHook.ParseTmpEnv(v, allowQ8: false));
    }

    /// <summary>The hosts that parse the variable on their own go through the same rule: q8_0 is BF16 there (no throw mid-forward, no load refusal), including the MLA hook's strict parser.</summary>
    [Fact]
    public void HostsWithTheirOwnParsers_IgnoreQ8_InsteadOfThrowing()
    {
        Assert.True(CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv("q8_0"));   // dense hybrid (refused at load before), Gemma 4 and dense-MoE admission, Nemotron-H sizing
        Assert.True(CudaMlaLoraHook.TmpBf16FromEnv("q8_0"));                          // MLA (threw mid-forward before)
        Assert.Throws<ArgumentException>(() => CudaMlaLoraHook.TmpBf16FromEnv("fp32"));
    }

    [Fact]
    public void TmpBytesFor_Q8_0_IsInt8PerRankPlusAnF16ScalePer32Ranks()
    {
        foreach (var (rows, rank) in new[] { (1, 1), (12, 6), (512, 6), (512, 32), (512, 33), (7, 64), (4096, 128) })
        {
            long nb = (rank + 31) / 32;
            long expect = ((long)rows * nb * 2 + 15 & ~15L) + (long)rows * rank;   // F16 scales [rows, ceil(rank/32)], 16-byte aligned, then int8 [rows, rank]
            Assert.Equal(expect, CudaMoeLoraHook.TmpBytesFor(rows, rank, CudaMoeLoraHook.TmpStorage.Q8_0));
            Assert.Equal((long)rows * rank * 2, CudaMoeLoraHook.TmpBytesFor(rows, rank, CudaMoeLoraHook.TmpStorage.Bf16));
            Assert.Equal((long)rows * rank * 4, CudaMoeLoraHook.TmpBytesFor(rows, rank, CudaMoeLoraHook.TmpStorage.F32));
            Assert.Equal(CudaMoeLoraHook.TmpBytesFor(rows, rank, true), CudaMoeLoraHook.TmpBytesFor(rows, rank, CudaMoeLoraHook.TmpStorage.Bf16));   // the bool overload keeps its meaning
            Assert.Equal(CudaMoeLoraHook.TmpBytesFor(rows, rank, false), CudaMoeLoraHook.TmpBytesFor(rows, rank, CudaMoeLoraHook.TmpStorage.F32));
        }
        Assert.True(CudaMoeLoraHook.TmpBytesFor(512, 16, CudaMoeLoraHook.TmpStorage.Q8_0) < CudaMoeLoraHook.TmpBytesFor(512, 16, CudaMoeLoraHook.TmpStorage.Bf16));
    }
}
