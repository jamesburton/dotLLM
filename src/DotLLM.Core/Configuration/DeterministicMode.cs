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
/// <para>Greedy requests (temperature 0) pin the MTP gate even when the variable is unset (#2479, see <see cref="PinsGreedyMtpGate"/>): greedy text is expected
/// to repeat, and on a host with noisy timing (Intel Arc, 3.6-13 tok/s run to run) the adaptive gate made it differ. Sampled requests keep the adaptive gate.
/// <c>DOTLLM_DETERMINISTIC=0</c> turns the greedy pin off (adaptive gate for greedy requests too); <c>=1</c> pins sampled requests as well. Only the MTP gate
/// follows the greedy pin; the other items above still need the variable.</para>
/// </remarks>
public static class DeterministicMode
{
    /// <summary>Environment variable that turns the mode on (<c>1</c> or <c>true</c>).</summary>
    public const string EnvVar = "DOTLLM_DETERMINISTIC";

    // Thread-local test override: 0 none (read the variable), 1 forced unset, 2 forced off, 3 forced on.
    [ThreadStatic] private static int t_override;

    /// <summary>True when <see cref="EnvVar"/> is <c>1</c> / <c>true</c>, or a thread-local <see cref="Override"/> says so.</summary>
    public static bool Enabled => Explicit == true;

    /// <summary>
    /// The explicit setting: true for <c>1</c> / <c>true</c>, false for <c>0</c> / <c>false</c>, null when unset (or any other value). A thread-local
    /// <see cref="Override"/> counts as explicit.
    /// </summary>
    public static bool? Explicit => t_override switch
    {
        1 => null,
        2 => false,
        3 => true,
        _ => Parse(Environment.GetEnvironmentVariable(EnvVar)),
    };

    /// <summary>
    /// True when a greedy request pins the MTP gate (#2479): unless the mode is explicitly off. Sampled requests pin only when <see cref="Enabled"/>.
    /// </summary>
    public static bool PinsGreedyMtpGate => Explicit != false;

    /// <summary>Parses the env value.</summary>
    public static bool IsOn(string? value) => Parse(value) == true;

    /// <summary>Parses the env value into the tri-state <see cref="Explicit"/> uses.</summary>
    public static bool? Parse(string? value)
        => value is "1" || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase) ? true
         : value is "0" || string.Equals(value, "false", StringComparison.OrdinalIgnoreCase) ? false
         : null;

    /// <summary>Test seam: forces the mode for the calling thread only (parallel tests do not see each other's); null behaves as if the variable were unset. Dispose to restore.</summary>
    public static IDisposable Override(bool? enabled)
    {
        int previous = t_override;
        t_override = enabled switch { null => 1, false => 2, true => 3 };
        return new Restore(previous);
    }

    private sealed class Restore(int previous) : IDisposable
    {
        public void Dispose() => t_override = previous;
    }
}
