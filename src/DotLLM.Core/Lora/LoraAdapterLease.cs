namespace DotLLM.Core.Lora;

/// <summary>
/// A hold on a registry adapter for as long as something runs with it (#2143): a request (queued or running), a generation session, a
/// scheduler slot. While any lease is held the adapter is not disposed, even after <see cref="ILoraAdapterRegistry.Unload"/> removed its
/// name; the last lease released disposes it, exactly once. <see cref="Dispose"/> releases the lease and is idempotent and thread-safe.
/// </summary>
/// <remarks>
/// Take one from <see cref="ILoraAdapterRegistry.Acquire"/>, keep it in a <c>using</c> (or a <c>finally</c>) spanning every forward that
/// passes <see cref="Adapter"/>, and never keep <see cref="Adapter"/> past the lease: a disposed adapter throws when it is used.
/// A holder that hands the adapter to work that may outlive it (the continuous-batch scheduler, whose sequence can still be inside a forward
/// after the caller's request was cancelled) gives that work its own lease with <see cref="Share"/>: re-acquiring by name would fail once the
/// name was unloaded.
/// </remarks>
public sealed class LoraAdapterLease : IDisposable
{
    private Action? _release;
    private readonly Func<LoraAdapterLease> _share;

    /// <summary>Creates a lease on <paramref name="adapter"/>; <paramref name="release"/> runs once, when this lease and every lease
    /// <see cref="Share">shared</see> from it have been disposed.</summary>
    /// <param name="adapter">The leased adapter.</param>
    /// <param name="release">Releases the hold (e.g. disposes an adapter the caller owns outright).</param>
    public LoraAdapterLease(ILoraAdapter adapter, Action release)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentNullException.ThrowIfNull(release);
        var count = new RefCount(adapter, release);
        Adapter = adapter;
        _release = count.Release;
        _share = count.Share;
    }

    /// <summary>Creates a lease whose <see cref="Share"/> is supplied by its issuer (the registry counts every shared lease itself).</summary>
    /// <param name="adapter">The leased adapter.</param>
    /// <param name="release">Releases this lease's hold; runs once, on the first <see cref="Dispose"/>.</param>
    /// <param name="share">Takes another hold on the same adapter and returns its lease; throws <see cref="ObjectDisposedException"/>
    /// when the adapter is already disposed.</param>
    public LoraAdapterLease(ILoraAdapter adapter, Action release, Func<LoraAdapterLease> share)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentNullException.ThrowIfNull(release);
        ArgumentNullException.ThrowIfNull(share);
        Adapter = adapter;
        _release = release;
        _share = share;
    }

    /// <summary>The leased adapter. Valid until this lease is disposed.</summary>
    public ILoraAdapter Adapter { get; }

    /// <summary>True once <see cref="Dispose"/> has run.</summary>
    public bool IsReleased => Volatile.Read(ref _release) is null;

    /// <summary>
    /// Takes another, independent lease on the same adapter (#2143): the adapter is disposed only when this lease and every shared one have
    /// been released. Works after the registry unloaded the name, as long as this lease is still held.
    /// </summary>
    /// <returns>A new lease the caller owns.</returns>
    /// <exception cref="ObjectDisposedException">This lease was already released.</exception>
    public LoraAdapterLease Share()
    {
        ObjectDisposedException.ThrowIf(IsReleased, this);
        return _share();
    }

    /// <summary>Releases the lease (once; later calls do nothing).</summary>
    public void Dispose() => Interlocked.Exchange(ref _release, null)?.Invoke();

    /// <summary>The hold count of a lease that was not issued by a registry; <c>release</c> runs when it reaches zero.</summary>
    private sealed class RefCount(ILoraAdapter adapter, Action release)
    {
        private int _count = 1;

        public void Release()
        {
            if (Interlocked.Decrement(ref _count) == 0) release();
        }

        public LoraAdapterLease Share()
        {
            int c;
            do
            {
                c = Volatile.Read(ref _count);
                if (c <= 0) throw new ObjectDisposedException(nameof(LoraAdapterLease), "Every lease on this adapter was already released.");
            }
            while (Interlocked.CompareExchange(ref _count, c + 1, c) != c);
            return new LoraAdapterLease(adapter, Release, Share);
        }
    }
}
