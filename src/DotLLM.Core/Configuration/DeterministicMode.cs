namespace DotLLM.Core.Configuration;

/// <summary>
/// Deterministic mode (#2369, #2270): <c>DOTLLM_DETERMINISTIC=1</c> pins every decision the engine would otherwise take from wall-clock measurements or from
/// free device memory, so the same build, model and arguments give bit-identical logits and the same greedy text in separate processes.
/// </summary>
/// <remarks>
/// <para>What the switch pins, and the measured cost of each (Qwen4-35B-A3B Q4_K_M, Strix Halo Vulkan, same-session A/B, see the issues):</para>
/// <list type="bullet">
/// <item>MTP: the adaptive gate (plain vs MTP arm, calibration round, per-position cost model, mid-request fall-back) is off, so MTP runs at its fixed
/// default draft length. Equivalent to <c>DOTLLM_MTP_ADAPTIVE=0</c>. About 2.4 % slower decode than the adaptive default on that model.</item>
/// <item>Vulkan qwen4exp: the rows per forward are the base 1024 instead of 2048 when free device memory happens to admit it (the two chunkings are not
/// bit-identical for a prompt over 1024 tokens). Equivalent to <c>DOTLLM_VK_PLANNED_ROWS=1024</c>. Prompts of 1024 tokens or fewer are unaffected.</item>
/// <item>CUDA CPU-expert leg: the GPU/CPU expert split is <c>fixed</c> (cost-model prior) unless <c>DOTLLM_CUDA_MOE_SPLIT</c> says otherwise: <c>frozen</c>
/// repeats within a process but each process calibrates its own split.</item>
/// </list>
/// <para>An explicit setting of the individual switch always wins over the umbrella. Plain greedy decode (<c>--no-mtp</c>) on Vulkan needs none of this for
/// prompts of 1024 tokens or fewer: it repeats across processes without it.</para>
/// </remarks>
public static class DeterministicMode
{
    /// <summary>Environment variable that turns the mode on (<c>1</c> or <c>true</c>).</summary>
    public const string EnvVar = "DOTLLM_DETERMINISTIC";

    [ThreadStatic] private static bool? t_override;

    /// <summary>True when <see cref="EnvVar"/> is <c>1</c> / <c>true</c>, or a thread-local <see cref="Override"/> says so.</summary>
    public static bool Enabled => t_override ?? IsOn(Environment.GetEnvironmentVariable(EnvVar));

    /// <summary>Parses the env value.</summary>
    public static bool IsOn(string? value) => value is "1" || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase);

    /// <summary>Test seam: forces the mode for the calling thread only (parallel tests do not see each other's); dispose to restore.</summary>
    public static IDisposable Override(bool enabled)
    {
        var previous = t_override;
        t_override = enabled;
        return new Restore(previous);
    }

    private sealed class Restore(bool? previous) : IDisposable
    {
        public void Dispose() => t_override = previous;
    }
}
