using DotLLM.Core.Attention;
using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// Binds a dense host's KV cache to the adapter (or the base model) that wrote it (#2359, epic #2143). Adapted q/k/v make the cached K/V adapter-dependent, so continuing a
/// cache (position &gt; 0) under another adapter or under the base model would silently blend two models. The recurrent hosts refuse this through <see cref="LoraOwnership"/>
/// (#2182); the dense CPU, CUDA and Vulkan hosts (and their pipeline / hybrid wrappers) use these helpers so every host refuses the same way, with the same exception type and message.
/// <para>
/// The owner is the adapter the forward APPLIES: a zero-scale adapter runs the base forward bit for bit, so it is the base model's (null). A forward at position 0 starts a new
/// sequence and rebinds. <see cref="Require"/> checks without recording (call it before any state changes); <see cref="Bind"/> checks and records.
/// </para>
/// </summary>
public static class KvAdapterOwnership
{
    private const string What = "KV cache";

    /// <summary>The adapter a forward applies: null for none and for a zero-scale adapter (which runs the base forward, so its cache is the base model's).</summary>
    /// <param name="adapter">The adapter passed to the forward.</param>
    /// <returns>The owner identity.</returns>
    public static ILoraAdapter? Applied(ILoraAdapter? adapter) => adapter is not null && !LoraScale.IsZero(adapter) ? adapter : null;

    /// <summary>Throws <see cref="LoraStateConflictException"/> when <paramref name="kvCache"/> cannot be continued under <paramref name="applied"/>; records nothing.</summary>
    /// <param name="kvCache">The sequence's cache, or null (cacheless forward: nothing to bind).</param>
    /// <param name="applied">The applied adapter (see <see cref="Applied"/>).</param>
    /// <param name="positions">The forward's positions; the first one decides whether it continues a sequence.</param>
    public static void Require(IKvCache? kvCache, ILoraAdapter? applied, ReadOnlySpan<int> positions)
    {
        if (kvCache is null || positions.IsEmpty) return;
        LoraOwnership.RequireCanBind(kvCache, applied, positions[0] > 0, kvCache.CurrentLength > 0, What);
    }

    /// <summary>Checks and records: binds <paramref name="kvCache"/> to <paramref name="applied"/>, throwing <see cref="LoraStateConflictException"/> for a foreign continuation.</summary>
    /// <param name="kvCache">The sequence's cache, or null.</param>
    /// <param name="applied">The applied adapter (see <see cref="Applied"/>).</param>
    /// <param name="positions">The forward's positions.</param>
    public static void Bind(IKvCache? kvCache, ILoraAdapter? applied, ReadOnlySpan<int> positions)
    {
        if (kvCache is null || positions.IsEmpty) return;
        LoraOwnership.Bind(kvCache, applied, positions[0] > 0, kvCache.CurrentLength > 0, What);
    }

    /// <summary>
    /// Whole-batch admission: checks every request of <paramref name="requests"/> against its cache's owner, including a cache that appears twice in the batch under different
    /// adapters, before ANY request runs. Records nothing; a refusal leaves every cache as it was.
    /// </summary>
    /// <param name="requests">The batch.</param>
    /// <exception cref="LoraStateConflictException">Some cache cannot be continued by its request.</exception>
    public static void RequireBatch(IReadOnlyList<SequenceForwardRequest> requests)
    {
        Dictionary<IKvCache, ILoraAdapter?>? first = null;
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            var applied = Applied(r.Adapter);
            Require(r.KvCache, applied, r.Positions.Span);
            if (r.KvCache is null) continue;
            first ??= new(ReferenceEqualityComparer.Instance);
            if (first.TryGetValue(r.KvCache, out var seen))
            {
                if (!ReferenceEquals(seen, applied))
                    throw new LoraStateConflictException(
                        $"The {What} is used by two requests of one batch under different LoRA adapters (or one under the base model): sequence state is never shared across adapters.");
            }
            else first[r.KvCache] = applied;
        }
    }

    /// <summary>Binds every cache of the batch to its request's applied adapter (call after <see cref="RequireBatch"/>).</summary>
    /// <param name="requests">The batch.</param>
    public static void BindBatch(IReadOnlyList<SequenceForwardRequest> requests)
    {
        for (int i = 0; i < requests.Count; i++)
            Bind(requests[i].KvCache, Applied(requests[i].Adapter), requests[i].Positions.Span);
    }
}
