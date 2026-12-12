using System.Reflection;
using System.Runtime.CompilerServices;
using DotLLM.Core.Lora;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2126: the stage-1 LoRA <c>tmp</c> default is BF16 on every model that has the option (CUDA dense hybrid, CUDA MoE hook, Vulkan dense hybrid, Vulkan MoE hybrid), F32 only via the
/// override / <c>DOTLLM_LORA_TMP=f32</c>, and on Vulkan only when the device has <c>storageBuffer16BitAccess</c> and the factors are 16-bit. The models are not constructed (no device): an uninitialised
/// instance is enough because each decision reads only its override, the env parser and the storage-capability seam. Mutants such as <c>LoraTmpBf16Override ?? false</c> in any of the four
/// properties (the default flipped back to F32) fail the first assertion of the matching test.
/// </summary>
[Collection(CudaCollection.Name)]
public sealed class LoraTmpDefaultTests
{
    private const BindingFlags Any = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;

    private static T Blank<T>() where T : class
    {
        var o = (T)RuntimeHelpers.GetUninitializedObject(typeof(T));
        GC.SuppressFinalize(o);
        return o;
    }

    private static bool Get(object o, string name) => (bool)o.GetType().GetProperty(name, Any)!.GetValue(o)!;
    private static void SetOverride(object o, string name, bool? v) => o.GetType().GetProperty(name, Any)!.SetValue(o, v);

    private static void SkipIfEnvSet() => Skip.If(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP") is not null, "DOTLLM_LORA_TMP is set; the default cannot be observed");

    [SkippableFact]
    public void CudaDenseHybrid_DefaultIsBf16_OverrideOptsOut()
    {
        SkipIfEnvSet();
        var m = Blank<CudaQwen3HybridDenseTransformerModel>();
        Assert.True(Get(m, "LoraTmpBf16"), "the default must be BF16");
        SetOverride(m, "LoraTmpBf16Override", false);
        Assert.False(Get(m, "LoraTmpBf16"));
        SetOverride(m, "LoraTmpBf16Override", true);
        Assert.True(Get(m, "LoraTmpBf16"));
    }

    /// <summary>The decode-graph key never consults the tmp mode when no adapter is active (a bad env value must not break plain decode); with an adapter it is the mode.</summary>
    [SkippableFact]
    public void CudaDenseHybrid_GraphKey_IgnoresTmpModeWithoutAdapter()
    {
        SkipIfEnvSet();
        var m = Blank<CudaQwen3HybridDenseTransformerModel>();
        Assert.False(Get(m, "GraphTmpBf16"), "no adapter: the key part is false whatever the mode");
        typeof(CudaQwen3HybridDenseTransformerModel).GetField("_lora", Any)!.SetValue(m, new LoraAdapter("k", 1, 1f, ["q_proj"]));
        Assert.True(Get(m, "GraphTmpBf16"), "adapter active: the key part is the (default BF16) mode");
        SetOverride(m, "LoraTmpBf16Override", false);
        Assert.False(Get(m, "GraphTmpBf16"));
    }

    [Fact]
    public void CudaDenseHybrid_BadEnvValue_FailsAtValidation_NamingTheValue()
    {
        // The parser is what ValidateLoraTmpEnv runs once at load; a typo must name itself.
        var ex = Assert.Throws<ArgumentException>(() => CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv("fp32"));
        Assert.Contains("fp32", ex.Message);
    }

    [SkippableFact]
    public void CudaMoeHook_DefaultIsBf16_OverrideOptsOut()
    {
        SkipIfEnvSet();
        var h = Blank<CudaMoeLoraHook>();
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Bf16, h.StorageEffective);   // the default must be BF16 (#2228: the TmpBf16 property became the three-way storage)
        Assert.True(h.TmpBf16Effective);
        h.TmpBf16Override = false;
        Assert.Equal(CudaMoeLoraHook.TmpStorage.F32, h.StorageEffective);
        Assert.False(h.TmpBf16Effective);
        h.TmpBf16Override = true;
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Bf16, h.StorageEffective);
        h.TmpStorageOverride = CudaMoeLoraHook.TmpStorage.Q8_0;   // the seam wins over the bool override
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Q8_0, h.StorageEffective);
        Assert.False(h.TmpBf16Effective);
    }

    private static bool Usable(object m, VulkanLoraAdapter.FactorFormat f) => (bool)m.GetType().GetMethod("Bf16TmpUsable", Any)!.Invoke(m, [f])!;

    private static void VulkanChecks<T>() where T : class
    {
        var m = Blank<T>();
        SetOverride(m, "Storage16BitOverride", true);   // a device with 16-bit storage
        Assert.True(Usable(m, VulkanLoraAdapter.FactorFormat.F16), "default: BF16 tmp with F16 factors");
        Assert.True(Usable(m, VulkanLoraAdapter.FactorFormat.BF16), "default: BF16 tmp with BF16 factors");
        Assert.False(Usable(m, VulkanLoraAdapter.FactorFormat.F32), "F32 factors (a measurement control) keep F32 tmp");
        SetOverride(m, "Storage16BitOverride", false);   // a device without it: fall back to F32 tmp
        Assert.False(Usable(m, VulkanLoraAdapter.FactorFormat.F16), "no storageBuffer16BitAccess: F32 tmp");
        SetOverride(m, "Storage16BitOverride", true);
        SetOverride(m, "LoraTmpBf16Override", false);   // the opt-out
        Assert.False(Usable(m, VulkanLoraAdapter.FactorFormat.F16));
    }

    [SkippableFact]
    public void VulkanDenseHybrid_DefaultIsBf16_FallsBackWithout16BitStorage() { SkipIfEnvSet(); VulkanChecks<VulkanQwen3HybridDenseTransformerModel>(); }

    [SkippableFact]
    public void VulkanMoeHybrid_DefaultIsBf16_FallsBackWithout16BitStorage() { SkipIfEnvSet(); VulkanChecks<VulkanQwen3MoeHybridTransformerModel>(); }
}
