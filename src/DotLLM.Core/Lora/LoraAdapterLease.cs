namespace DotLLM.Core.Lora;

/// <summary>
/// A hold on a registry adapter for as long as something runs with it (#2143): a request (queued or running), a generation session, a
/// scheduler slot. While any lease is held the adapter is not disposed, even after <see cref="ILoraAdapterRegistry.Unload"/> removed its
/// name; the last lease released disposes it, exactly once. <see cref="Dispose"/> releases the lease and is idempotent and thread-safe.
/// </summary>
/// <remarks>
/// Take one from <see cref="ILoraAdapterRegistry.Acquire"/>, keep it in a <c>using</c> (or a <c>finally</c>) spanning every forward that
/// passes <see cref="Adapter"/>, and never keep <see cref="Adapter"/> past the lease: a disposed adapter throws when it is used.
/// </remarks>
public sealed class LoraAdapterLease : IDisposable
{
    private Action? _release;

    /// <summary>Creates a lease on <paramref name="adapter"/>; <paramref name="release"/> runs once, on the first <see cref="Dispose"/>.</summary>
    /// <param name="adapter">The leased adapter.</param>
    /// <param name="release">Releases the hold (the registry's reference count).</param>
    public LoraAdapterLease(ILoraAdapter adapter, Action release)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentNullException.ThrowIfNull(release);
        Adapter = adapter;
        _release = release;
    }

    /// <summary>The leased adapter. Valid until this lease is disposed.</summary>
    public ILoraAdapter Adapter { get; }

    /// <summary>True once <see cref="Dispose"/> has run.</summary>
    public bool IsReleased => Volatile.Read(ref _release) is null;

    /// <summary>Releases the lease (once; later calls do nothing).</summary>
    public void Dispose() => Interlocked.Exchange(ref _release, null)?.Invoke();
}
