using DotLLM.Core.Configuration;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// What <see cref="PrefillScratchPlanner"/> drives: a model that can allocate, for real, everything a forward of a given size touches. Every method
/// is idempotent (a buffer that is already large enough costs a comparison) and signals "does not fit" with
/// <see cref="DeviceMemoryAdmissionException"/>; none of them may touch K/V rows or recurrent state.
/// </summary>
internal interface IPrefillScratchHost
{
    /// <summary>Allocates what does not depend on the chunk but is otherwise allocated lazily inside a forward (expert streaming rings, MTP head cells).</summary>
    /// <param name="scratchHeld">Scratch of an earlier forward is still allocated: an optional consumer that does not fit must refuse (it is retried without that scratch) instead of switching itself off.</param>
    void EnsureFixed(bool scratchHeld);

    /// <summary>Allocates every buffer a chunk of <paramref name="rows"/> rows uses, including a one-row LM head.</summary>
    void EnsureRows(int rows);

    /// <summary>Allocates the LM head's scratch for tiles of <paramref name="tileRows"/> rows.</summary>
    void EnsureHeadTile(int tileRows);

    /// <summary>Frees everything <see cref="EnsureRows"/> and <see cref="EnsureHeadTile"/> allocated (never <see cref="EnsureFixed"/>'s buffers); the device is idle afterwards.</summary>
    void ReleaseScratch();

    /// <summary>Gives up an optional fixed consumer (the streaming rings) so the smallest chunk can run; false when there is none left.</summary>
    bool GiveUpOptional();
}

/// <summary>
/// Chooses a forward's internal chunk by allocating it (#2292). The previous chooser estimated the chunk's bytes and left headroom for the buffers a
/// forward allocates later; each forgotten buffer exhausted a 12 GB card after K/V and recurrent state had already moved. Here nothing is estimated:
/// <see cref="Prepare"/> runs before any state changes, allocates every buffer the forward can touch at the candidate chunk, and on a refusal frees the
/// whole attempt and halves the chunk. Scratch is the lowest-priority consumer between forwards: <see cref="Yield"/> hands all of it back to an allocation
/// that must succeed (K/V growth, a checkpoint, an adapter), and the next <see cref="Prepare"/> re-allocates what fits then.
/// </summary>
/// <remarks>Not thread-safe: it lives on the model's forward thread. It holds no device handle, so its logic is tested against a simulated card without a GPU.</remarks>
internal sealed class PrefillScratchPlanner(IPrefillScratchHost host, int maxRows, int floorRows, int decisionRows, int headTileMax, Action<string>? log = null)
{
    /// <summary>Head tiles below this many rows expand the whole head weight for almost no rows; the next step down is the one-row in-place path.</summary>
    internal const int HeadTileMin = 16;

    private int _inUse;
    private bool _held;
    private int _headWanted, _headTile;

    /// <summary>
    /// The automatic chunk (0 until a forward longer than the decision threshold chose it). It shrinks whenever a forward needs buffers that no longer fit beside it, and may grow
    /// back by one doubling (#2343), but only at the start of a new sequence and under the rule documented on <see cref="GrowAfterForwards"/>: it never changes within a sequence
    /// because of growth, and a card that stays tight does not oscillate.
    /// </summary>
    public int ChosenRows { get; private set; }

    /// <summary>
    /// Forwards that must run without a refusal after the chunk last shrank (or a growth failed) before a new sequence may try one doubling of it (#2343). Each failed attempt doubles
    /// the wait (up to <see cref="MaxGrowBackoff"/> times this), so a card that stays tight pays for an attempt rarely; a growth that succeeds resets it.
    /// </summary>
    internal const int GrowAfterForwards = 8;

    /// <summary>Upper bound of the failed-attempt backoff, as a multiple of <see cref="GrowAfterForwards"/>.</summary>
    internal const int MaxGrowBackoff = 32;

    private int _cleanForwards, _growWait = GrowAfterForwards;

    /// <summary>Times the chunk grew back after a shrink.</summary>
    public int Growths { get; private set; }

    /// <summary>Growth attempts that found no room (each left the chunk as it was).</summary>
    public int FailedGrowths { get; private set; }

    /// <summary>Times the chunk had to shrink after it was chosen.</summary>
    public int StepDowns { get; private set; }

    /// <summary>LM-head rows per tile of the last prepared forward.</summary>
    public int HeadTileRows => Math.Max(1, _headTile);

    /// <summary>True while scratch is in use (a forward or a draft step is running): <see cref="Yield"/> then refuses.</summary>
    public bool Busy => _inUse > 0;

    /// <summary>Marks the scratch as in use until the returned scope is disposed.</summary>
    public UseScope Use() => new(this);

    internal readonly struct UseScope : IDisposable
    {
        private readonly PrefillScratchPlanner _owner;
        public UseScope(PrefillScratchPlanner owner) { _owner = owner; owner._inUse++; }
        public void Dispose() => _owner._inUse--;
    }

    /// <summary>
    /// Allocates the scratch of a forward of <paramref name="tokens"/> rows returning <paramref name="headRows"/> logit rows, and returns its rows per chunk.
    /// Call before the forward changes any state: a refusal throws with the attempt freed and nothing else touched.
    /// </summary>
    /// <param name="tokens">Rows of the forward.</param>
    /// <param name="headRows">Logit rows it returns.</param>
    /// <param name="pinnedRows">An explicit chunk (refused, never shrunk, and above the floor never at the price of the optional consumers), or 0 for the automatic one.</param>
    /// <param name="newSequence">The forward starts a new sequence (position 0): the only moment the chunk may grow back (#2343), because a chunk that changes inside a sequence changes the GEMM shapes, and with them the last bits of the logits, between otherwise identical requests.</param>
    /// <exception cref="DeviceMemoryAdmissionException">Not even the smallest chunk fits.</exception>
    public int Prepare(int tokens, int headRows, int pinnedRows, bool newSequence = false)
    {
        using var use = Use();   // the Ensure calls below go through the same admission that may ask for a Yield
        bool pinned = pinnedRows > 0, decide = false, grow = false;
        int start, floor;
        if (pinned) start = floor = Math.Min(tokens, pinnedRows);
        else if (ChosenRows == 0 && tokens > decisionRows) { start = maxRows; floor = floorRows; decide = true; }
        else
        {
            start = ChosenRows > 0 ? Math.Min(tokens, ChosenRows) : tokens; floor = Math.Min(start, floorRows);
            // One doubling at a time, and only when this forward would run at the larger chunk (so the allocation proves exactly the chunk it will use).
            grow = newSequence && ChosenRows > 0 && ChosenRows < maxRows && _cleanForwards >= _growWait && tokens >= Math.Min(maxRows, ChosenRows * 2);
        }

        int rows;
        if (grow)
        {
            int want = Math.Min(maxRows, ChosenRows * 2);
            try
            {
                rows = StepDown(want, want, mayGiveUpOptional: false);   // never at the price of the optional consumers
                ChosenRows = rows;
                Growths++;
                _cleanForwards = 0; _growWait = GrowAfterForwards;
                log?.Invoke($"prefill chunk grew back to {rows} rows: the card has room again, and this is a new sequence");
                PrepareHead(Math.Min(rows, headRows), rows);
                return Math.Min(tokens, rows);
            }
            catch (DeviceMemoryAdmissionException)
            {
                FailedGrowths++;
                _cleanForwards = 0; _growWait = Math.Min(_growWait * 2, GrowAfterForwards * MaxGrowBackoff);   // StepDown released the attempt: carry on at the current chunk
            }
        }
        rows = StepDown(start, floor);
        if (decide)
        {
            ChosenRows = rows;
            log?.Invoke($"prefill chunk: {rows} rows (largest of {maxRows}..{floorRows} whose every buffer was allocated; override with DOTLLM_Q4E_CUDA_CHUNK)");
            if (rows < decisionRows)
                log?.Invoke($"WARNING: only a {rows}-row prefill chunk fits the free device memory; prompt processing will be slower (offload more layers with --n-cpu-moe, or lower the context)");
        }
        else if (rows < start)
        {
            ChosenRows = rows;
            _cleanForwards = 0;
            StepDowns++;
            log?.Invoke($"prefill chunk reduced to {rows} rows: the forward needs buffers that no longer fit beside {start} rows (the CPU/GPU expert split, and with it the last bits of the logits, can change)");
        }
        if (!decide && rows >= start) _cleanForwards++;   // a forward that stepped down is not a clean one
        PrepareHead(Math.Min(rows, headRows), rows);
        return Math.Min(tokens, rows);
    }

    /// <summary>
    /// Hands every scratch byte back to the device so another allocation can succeed. False (nothing done) while scratch is in use or when none is held.
    /// </summary>
    public bool Yield()
    {
        if (Busy || !_held) return false;
        Release();
        return true;
    }

    /// <summary>
    /// Whether the scratch still fits once <paramref name="hold"/> has set memory aside for a later allocation, shrinking the chunk if it must. The
    /// answer is found by allocating, so a true here is a chunk that will run. A false leaves the chunk as it was.
    /// </summary>
    /// <param name="hold">Reserves the later allocation's bytes until disposed; null when they do not fit even with no scratch held.</param>
    public bool TryMakeRoom(Func<IDisposable?> hold)
    {
        if (Busy) return false;
        if (_held) Release();
        using var use = Use();
        using var held = hold();
        if (held is null) return false;
        int start = ChosenRows > 0 ? ChosenRows : floorRows;
        try
        {
            int rows = StepDown(start, Math.Min(start, floorRows), mayGiveUpOptional: false);
            if (rows < start)
            {
                ChosenRows = rows;
                StepDowns++;
                _cleanForwards = 0;
                log?.Invoke($"prefill chunk reduced to {rows} rows to make room for a larger context");
            }
            return true;
        }
        catch (DeviceMemoryAdmissionException) { return false; }
    }

    private int StepDown(int start, int floor, bool mayGiveUpOptional = true)
    {
        bool retry = _held;   // buffers of an earlier, differently shaped forward may be in the way: the first refusal retries the same chunk without them
        for (int rows = start; ;)
        {
            try
            {
                _held = true;
                host.EnsureFixed(scratchHeld: retry);
                host.EnsureRows(rows);
                return rows;
            }
            catch (Exception e) when (IsRefusal(e))
            {
                Release();
                if (retry) { retry = false; continue; }
                if (rows > floor) { rows = Math.Max(floor, rows / 2); continue; }
                if (mayGiveUpOptional && rows <= floorRows && host.GiveUpOptional()) continue;   // a pinned chunk above the floor is refused instead
                if (e is DeviceMemoryAdmissionException) throw;
                throw new DeviceMemoryAdmissionException($"The forward's scratch for {rows} rows does not fit the device: {e.Message}");
            }
        }
    }

    // An all-rows head (perplexity) must not shrink the chunk: its tile steps down on its own, to the one-row path EnsureRows has already sized.
    private void PrepareHead(int want, int rows)
    {
        want = Math.Clamp(want, 1, headTileMax);
        if (want <= _headWanted) return;   // already decided for at least this many rows
        for (int tile = want; tile > 1; tile = tile / 2 >= HeadTileMin ? tile / 2 : 1)
        {
            try { host.EnsureHeadTile(tile); _headWanted = want; _headTile = tile; return; }
            catch (Exception e) when (IsRefusal(e))
            {
                Release();
                _held = true;
                host.EnsureRows(rows);   // fitted a moment ago, with nothing else allocated since
            }
        }
        _headWanted = want; _headTile = 1;
        if (want > 1) log?.Invoke($"LM head: no room for a multi-row tile, the {want}-row head runs one row at a time (in place, slower)");
    }

    private void Release()
    {
        host.ReleaseScratch();
        _held = false;
        _headWanted = _headTile = 0;
    }

    /// <summary>An admission refusal, or the driver's own out-of-memory (CUresult 2) when another process took the memory in between.</summary>
    internal static bool IsRefusal(Exception e) => e is DeviceMemoryAdmissionException or CudaException { ErrorCode: 2 };
}
