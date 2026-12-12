using DotLLM.Cuda;
using DotLLM.Tests.GpuGuard;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Xunit.Sdk;

namespace DotLLM.Tests.Unit.Conventions;

/// <summary>
/// #2190: CPU-only tests of the GPU-lock guard. Nothing here may touch real hardware: the entry-point test
/// swaps in a hook that throws a sentinel for the calling thread only, so the guarded method never reaches
/// native code, and every other thread keeps the real hook.
/// </summary>
public sealed class GpuLockGuardTests
{
    private sealed class Sentinel : Exception { }

    [ThreadStatic] private static bool t_probe;

    private static Func<string, string?> Env(params (string, string)[] vars)
    {
        var d = vars.ToDictionary(v => v.Item1, v => v.Item2, StringComparer.Ordinal);
        return k => d.TryGetValue(k, out var v) ? v : null;
    }

    [Fact]
    public void EnvUnset_Skips()
    {
        Assert.False(GpuLockGuard.IsAllowed(Env()));
        Assert.Throws<GpuLockGuardException>(() => GpuLockGuard.Check(Env()));
    }

    [Theory]
    [InlineData("0")]
    [InlineData("true")]
    [InlineData("")]
    public void EnvNotExactlyOne_Skips(string value)
        => Assert.False(GpuLockGuard.IsAllowed(Env((GpuLockGuard.EnvVar, value))));

    [Fact]
    public void EnvOne_ProceedsToNormalAvailabilityCheck()
    {
        Assert.True(GpuLockGuard.IsAllowed(Env((GpuLockGuard.EnvVar, "1"))));
        GpuLockGuard.Check(Env((GpuLockGuard.EnvVar, "1"))); // does not throw
    }

    [Theory]
    [InlineData("CI", "true")]
    [InlineData("CI", "1")]
    [InlineData("GITHUB_ACTIONS", "true")]
    public void Ci_ProceedsUnchanged(string name, string value)
        => Assert.True(GpuLockGuard.IsAllowed(Env((name, value))));

    [Fact]
    public void SkipMessage_IsTheDocumentedOne()
        => Assert.Equal("GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)",
            new GpuLockGuardException().Message);

    [Fact]
    public void GuardIsInstalledInBothBackends()
    {
        Assert.NotNull(VulkanTestGate.Hook);
        Assert.NotNull(CudaTestGate.Hook);
    }

    [Fact]
    public void GuardFailure_IsReportedAsSkipped_OtherFailuresAreNot()
    {
        var test = new StubTest();
        string guard = typeof(GpuLockGuardException).FullName!;

        var skipped = GpuLockGuardTestFramework.ConvertForTest(
            new TestFailed(test, 0m, "", ["System.TypeInitializationException", guard], ["x", "y"], ["", ""], [-1, 0]));
        var skip = Assert.IsAssignableFrom<ITestSkipped>(skipped);
        Assert.Equal(GpuLockGuard.SkipMessage, skip.Reason);

        var other = new TestFailed(test, 0m, "", ["System.InvalidOperationException"], ["x"], [""], [-1]);
        Assert.Same(other, GpuLockGuardTestFramework.ConvertForTest(other));
    }

    /// <summary>
    /// Every native device probe/create entry point calls its gate before anything native. With the sentinel
    /// armed the call must throw it; if a gate call were removed the method would run on (returning false /
    /// throwing a driver error on a box without that driver) and this fails. Vulkan entries are included, but
    /// the sentinel throws first so no device is ever created here.
    /// </summary>
    [Fact]
    public void EveryDeviceEntryPoint_CallsItsGateFirst()
    {
        var realVulkan = VulkanTestGate.Hook;
        var realCuda = CudaTestGate.Hook;
        VulkanTestGate.Hook = () => { if (t_probe) throw new Sentinel(); realVulkan?.Invoke(); };
        CudaTestGate.Hook = () => { if (t_probe) throw new Sentinel(); realCuda?.Invoke(); };
        t_probe = true;
        try
        {
            AssertGated("VulkanDevice.IsAvailable", () => VulkanDevice.IsAvailable());
            AssertGated("VulkanDevice.Create()", () => VulkanDevice.Create());
            AssertGated("VulkanDevice.Create(0)", () => VulkanDevice.Create(0));
            AssertGated("VulkanDevice.PhysicalDeviceCount", () => VulkanDevice.PhysicalDeviceCount());
            AssertGated("VulkanDevice.EnumeratePhysicalDevices", () => VulkanDevice.EnumeratePhysicalDevices());
            AssertGated("CudaDevice.IsAvailable", () => CudaDevice.IsAvailable());
            AssertGated("CudaDevice.GetDeviceCount", () => CudaDevice.GetDeviceCount());
            AssertGated("CudaDevice.TryGetDriverVersion", () => CudaDevice.TryGetDriverVersion());
            AssertGated("CudaDevice.GetDevice", () => CudaDevice.GetDevice(0));
            AssertGated("CudaContext.Create", () => CudaContext.Create(0));
            AssertGated("new CudaBackend", () => new CudaBackend());
        }
        finally
        {
            t_probe = false;
            VulkanTestGate.Hook = realVulkan;
            CudaTestGate.Hook = realCuda;
        }
    }

    private static void AssertGated(string entry, Action call)
    {
        try { call(); }
        catch (Sentinel) { return; }
        catch (Exception e) { Assert.Fail($"{entry} threw {e.GetType().Name} instead of reaching its gate first"); }
        Assert.Fail($"{entry} returned without calling its gate");
    }

    private sealed class StubTest : LongLivedMarshalByRefObject, ITest
    {
        public string DisplayName => "stub";
        public ITestCase TestCase { get; } = MakeCase();

        private static XunitTestCase MakeCase()
        {
            var type = typeof(GpuLockGuardTests);
            var collection = new TestCollection(new TestAssembly(Reflector.Wrap(type.Assembly)), null, "stub");
            var method = new TestMethod(new TestClass(collection, Reflector.Wrap(type)),
                Reflector.Wrap(type.GetMethod(nameof(EnvUnset_Skips))!));
            return new XunitTestCase(new NullMessageSink(), TestMethodDisplay.Method, TestMethodDisplayOptions.None, method);
        }
    }
}
