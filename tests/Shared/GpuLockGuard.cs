// #2190: shared (linked into DotLLM.Tests.Unit and DotLLM.Tests.Integration) GPU-lock guard.
//
// GPU tests on the shared dev box must run only while the process holds the machine-wide GPU lock.
// Loose --filter substrings kept dragging Vulkan/CUDA classes into unlocked runs, so the suite itself now
// refuses: every native entry point that probes or creates a Vulkan/CUDA device calls a test gate
// (VulkanTestGate / CudaTestGate, null in production) which this file installs. Unless DOTLLM_GPU_TESTS=1
// (or the process runs in CI) the gate throws GpuLockGuardException BEFORE any native call, and the custom
// test framework below reports that as a SKIPPED test (never a pass, never a failure).

using System.Runtime.CompilerServices;
using Xunit;
using Xunit.Abstractions;
using Xunit.Sdk;

// The [assembly: TestFramework] attribute is declared in each csproj (it needs $(AssemblyName)).

namespace DotLLM.Tests.GpuGuard;

/// <summary>Thrown by the device gate when a test reaches a GPU while <c>DOTLLM_GPU_TESTS</c> is not 1.</summary>
public sealed class GpuLockGuardException : Exception
{
    /// <summary>Creates the exception with the standard skip message.</summary>
    public GpuLockGuardException() : base(GpuLockGuard.SkipMessage) { }
}

/// <summary>The guard policy and its installation into the Vulkan/CUDA test gates.</summary>
public static class GpuLockGuard
{
    /// <summary>Environment variable that must be 1 (and only while the GPU lock is held) for GPU tests to run.</summary>
    public const string EnvVar = "DOTLLM_GPU_TESTS";

    /// <summary>Skip reason reported for every GPU test refused by the guard.</summary>
    public const string SkipMessage =
        "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)";

    /// <summary>
    /// True when GPU access is permitted: <c>DOTLLM_GPU_TESTS=1</c>, or a CI process (<c>CI</c> true/1 or
    /// <c>GITHUB_ACTIONS</c> true), where there is no GPU and the normal availability checks must run unchanged.
    /// </summary>
    public static bool IsAllowed(Func<string, string?> getEnv)
    {
        if (getEnv(EnvVar) == "1") return true;
        string? ci = getEnv("CI");
        return string.Equals(ci, "true", StringComparison.OrdinalIgnoreCase) || ci == "1"
            || string.Equals(getEnv("GITHUB_ACTIONS"), "true", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The gate body: throws <see cref="GpuLockGuardException"/> unless <see cref="IsAllowed"/>.</summary>
    public static void Check(Func<string, string?> getEnv)
    {
        if (!IsAllowed(getEnv)) throw new GpuLockGuardException();
    }

    private static void CheckProcessEnv() => Check(Environment.GetEnvironmentVariable);

    /// <summary>Installs the guard into both backends' test gates.</summary>
    public static void Install()
    {
        DotLLM.Vulkan.VulkanTestGate.Hook = CheckProcessEnv;
        DotLLM.Cuda.CudaTestGate.Hook = CheckProcessEnv;
    }

    [ModuleInitializer]
    internal static void InstallOnLoad() => Install();
}

/// <summary>xunit framework that turns <see cref="GpuLockGuardException"/> failures into skips.</summary>
public sealed class GpuLockGuardTestFramework : XunitTestFramework
{
    /// <summary>Creates the framework.</summary>
    public GpuLockGuardTestFramework(IMessageSink diagnosticMessageSink) : base(diagnosticMessageSink) { }

    /// <inheritdoc/>
    protected override ITestFrameworkExecutor CreateExecutor(System.Reflection.AssemblyName assemblyName)
        => new Executor(assemblyName, SourceInformationProvider, DiagnosticMessageSink);

    private sealed class Executor : XunitTestFrameworkExecutor
    {
        public Executor(System.Reflection.AssemblyName assemblyName, ISourceInformationProvider sourceInformationProvider,
            IMessageSink diagnosticMessageSink) : base(assemblyName, sourceInformationProvider, diagnosticMessageSink) { }

        protected override void RunTestCases(IEnumerable<IXunitTestCase> testCases, IMessageSink executionMessageSink,
            ITestFrameworkExecutionOptions executionOptions)
            => base.RunTestCases(testCases, new SkipConvertingSink(executionMessageSink), executionOptions);
    }

    private sealed class SkipConvertingSink : LongLivedMarshalByRefObject, IMessageSink
    {
        private static readonly string s_guardType = typeof(GpuLockGuardException).FullName!;
        private readonly IMessageSink _inner;

        public SkipConvertingSink(IMessageSink inner) => _inner = inner;

        public bool OnMessage(IMessageSinkMessage message)
            => _inner.OnMessage(Convert(message));

        /// <summary>Failure whose exception chain contains the guard exception (also via type initializers and fixtures) becomes a skip.</summary>
        internal static IMessageSinkMessage Convert(IMessageSinkMessage message)
        {
            if (message is ITestFailed failed && failed.ExceptionTypes.Contains(s_guardType))
                return new TestSkipped(failed.Test, GpuLockGuard.SkipMessage);
            return message;
        }
    }

    /// <summary>Exposed for the guard's own unit test.</summary>
    internal static IMessageSinkMessage ConvertForTest(IMessageSinkMessage message) => SkipConvertingSink.Convert(message);
}
