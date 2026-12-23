namespace DotLLM.Tests.Integration.Fixtures;

/// <summary>xunit-dependent half of <see cref="TestModelSizeCap"/>; not linked into the benchmarks project.</summary>
internal static partial class TestModelSizeCap
{
    /// <summary>Throws <see cref="Xunit.SkipException"/> naming the cap when <paramref name="path"/> is over it. For <c>[SkippableFact]</c> tests.</summary>
    internal static void SkipIfOver(string? path)
    {
        if (CheckPath(path) is { } message)
            throw new Xunit.SkipException(message);
    }
}
