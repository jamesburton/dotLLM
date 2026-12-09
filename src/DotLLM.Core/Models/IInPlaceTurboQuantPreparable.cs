using DotLLM.Core.Configuration;

namespace DotLLM.Core.Models;

/// <summary>
/// A host whose in-place TurboQuant KV needs per-request, per-instance preparation before <see cref="IModel.SupportsInPlaceTurboQuant"/> can
/// answer (#2299): the Qwen4Exp hosts (CPU, Vulkan, CUDA) take their KV format from the request, not from a process-wide switch or a
/// load-time environment variable, so one process can hold two models in two formats. The shared TurboQuant entry point
/// (<c>TurboQuantKv.PostLoadRefusal</c> / <c>CreateFactory</c>) calls it for every request before asking the capability.
/// </summary>
public interface IInPlaceTurboQuantPreparable
{
    /// <summary>
    /// Builds, for this instance only, whatever the host needs to run <paramref name="kv"/> in place (codec constants, twin kernels, the
    /// per-instance K/V format), and returns whether it now can. False changes nothing: the capability then says no and the request is
    /// refused. Idempotent: repeating the same request is a no-op, and a different request once the model's KV is in use (a state or
    /// cache handed out, a forward run) throws rather than silently rebuilding. Never sets a process-wide static and never falls back to another cache format.
    /// </summary>
    /// <param name="kv">The TurboQuant request (both sides MSE TurboQuant).</param>
    /// <returns>Whether the host is ready to run the request in place.</returns>
    bool TryPrepareInPlaceTurboQuantKv(KvCacheConfig kv);

    /// <summary>
    /// Whether this instance is an Edge0 latent-MoE host (a qwen4exp skeleton with the experts in a strata pack). TurboQuant KV is not validated for it (#2299), so
    /// the shared support check refuses it with its own message on every backend. Default false.
    /// </summary>
    bool IsEdge0Host => false;
}
