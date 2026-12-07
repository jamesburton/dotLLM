using System.Reflection;
using System.Runtime.CompilerServices;
using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2143: the CUDA MLA LoRA hook's stage-1 <c>tmp</c> is BF16 by default and F32 only through the override or <c>DOTLLM_LORA_TMP=f32</c> (owner decision 2026-12-03). The MLA
/// counterpart of <c>LoraTmpDefaultTests</c>, which PR #2142 adds for the other four hooks (kept in its own file so the two PRs do not both create that one). No device: an
/// uninitialised hook is enough, because the decision reads only the override and the env parser.
/// Mutants, both run and reverted: the default flipped to F32 (<c>TmpBf16Override ?? false</c>) fails the first assertion of the first test; an unset value handed to the shared parser
/// as it is on this branch (unset = F32 until #2142 lands) fails both tests.
/// </summary>
[Collection(CudaCollection.Name)]
public sealed class CudaMlaLoraTmpDefaultTests
{
    [SkippableFact]
    public void MlaHook_TmpDefaultIsBf16_F32IsTheOptOut()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP") is not null, "DOTLLM_LORA_TMP is set; the default cannot be observed");
        var hook = (CudaMlaLoraHook)RuntimeHelpers.GetUninitializedObject(typeof(CudaMlaLoraHook));
        PropertyInfo tmpBf16 = typeof(CudaMlaLoraHook).GetProperty("TmpBf16", BindingFlags.Instance | BindingFlags.NonPublic)!;
        Assert.True((bool)tmpBf16.GetValue(hook)!, "the default must be BF16");
        hook.TmpBf16Override = false;
        Assert.False((bool)tmpBf16.GetValue(hook)!);
        hook.TmpBf16Override = true;
        Assert.True((bool)tmpBf16.GetValue(hook)!);
    }

    /// <summary>The env values: unset and <c>bf16</c> are BF16, <c>f32</c> is the opt-out, anything else is an error naming the value (the shared strict parser).</summary>
    [Fact]
    public void MlaHook_TmpEnv_ParsesLikeTheOtherHooks()
    {
        Assert.True(CudaMlaLoraHook.TmpBf16FromEnv(null));
        Assert.True(CudaMlaLoraHook.TmpBf16FromEnv("  "));
        Assert.True(CudaMlaLoraHook.TmpBf16FromEnv("bf16"));
        Assert.True(CudaMlaLoraHook.TmpBf16FromEnv("BF16"));
        Assert.False(CudaMlaLoraHook.TmpBf16FromEnv("f32"));
        Assert.False(CudaMlaLoraHook.TmpBf16FromEnv("F32"));
        var ex = Assert.Throws<ArgumentException>(() => CudaMlaLoraHook.TmpBf16FromEnv("fp32"));
        Assert.Contains("fp32", ex.Message);
    }

    /// <summary>The scratch the default buys: half the F32 size.</summary>
    [Fact]
    public void DefaultTmp_IsHalfTheF32Bytes()
        => Assert.Equal(CudaMlaLoraHook.TmpBytesFor(4096, 16, bf16: false), 2 * CudaMlaLoraHook.TmpBytesFor(4096, 16, bf16: true));
}
