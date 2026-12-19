using System.Diagnostics;
using System.Runtime.InteropServices;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// CPU leg of the generic CUDA MoE host (<c>--cpu-moe</c> / <c>--n-cpu-moe</c>, #1187): computes one layer call's routed
/// experts on the CPU, reading the expert banks straight from the mmap'd GGUF (no pinned or host second copy of the
/// weights, #1156), with the CPU model's own kernels (<see cref="MoeSwiGluMlp.ExecuteRoutedFromAssignments"/>).
/// </summary>
/// <remarks>
/// Only activations cross the link: the F32 expert input and the top-k weights down (<c>seqLen × (hidden + topK)</c>
/// floats), the routed sum up (<c>seqLen × hidden</c>). The device keeps the router, the shared expert and everything else.
/// On multi-token calls <see cref="Stream"/> (when present) moves part of the experts to the GPU (#1202).
/// </remarks>
internal sealed unsafe class CudaMoeHostExperts : IDisposable
{
    private readonly ComputeThreadPool? _pool;

    /// <summary>The leg's compute pool (null with one thread). A host op that runs between legs (the Qwen4-Exp n-gram layer, #2184) borrows it instead of
    /// starting a second set of spinning workers that would oversubscribe the cores.</summary>
    internal ComputeThreadPool? Pool => _pool;
    private readonly bool _packedLegacyExperts;
    private float* _host;          // [hidden rows | routed rows | top-k weights], F32
    private long _hostFloats;
    private readonly List<GCHandle> _hostJobs = [];
    private Exception? _hostJobError;

    /// <summary>Bumped whenever the pinned activation buffer moves: a captured graph that copies through it is then stale.</summary>
    public int Generation { get; private set; }

    /// <summary>Creates the CPU leg.</summary>
    /// <param name="threads">Total CPU threads of the leg, including the forward's own thread (1 = no pool).</param>
    /// <param name="packedLegacyExperts">Use the packed x Q8_1 dot for legacy quant banks, as the CPU model does for Flint.</param>
    public CudaMoeHostExperts(int threads, bool packedLegacyExperts)
    {
        _pool = threads >= 2 ? new ComputeThreadPool(threads) : null;
        _packedLegacyExperts = packedLegacyExperts;
    }

    /// <summary>Test seam (mutants of the CPU leg's runtime LoRA, #2184), default none.</summary>
    internal enum LoraMutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Drops every <c>down_proj</c> expert delta, keeps gate and up.</summary>
        DropDown,
        /// <summary>Applies <c>alpha / rank</c> x 0.5.</summary>
        HalfScale,
        /// <summary>Looks every expert's delta up under expert id <c>(e + 1) % E</c>.</summary>
        WrongExpert,
    }

    /// <summary>Test seam: the active CPU-leg LoRA mutant.</summary>
    internal static LoraMutant TestLoraMutant { get; set; }

    private sealed class MutatedAdapter(DotLLM.Core.Lora.ILoraAdapter inner, LoraMutant mutant, int numExperts) : DotLLM.Core.Lora.ILoraAdapter
    {
        public string Name => inner.Name;
        public int Rank => inner.Rank;
        public float Alpha => mutant == LoraMutant.HalfScale ? inner.Alpha * 0.5f : inner.Alpha;
        public int RankFor(in DotLLM.Core.Lora.LoraLayerWeights w) => inner.RankFor(in w);
        public float ScaleFor(in DotLLM.Core.Lora.LoraLayerWeights w) => mutant == LoraMutant.HalfScale ? inner.ScaleFor(in w) * 0.5f : inner.ScaleFor(in w);
        public IReadOnlyList<string> TargetModules => inner.TargetModules;
        public bool IsCompatible(DotLLM.Core.Models.ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
        public DotLLM.Core.Lora.LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, DotLLM.Core.Lora.LoraRegion region = DotLLM.Core.Lora.LoraRegion.Any)
        {
            if (mutant == LoraMutant.DropDown && projName.EndsWith(".down_proj", StringComparison.Ordinal)) return null;
            if (mutant == LoraMutant.WrongExpert && projName.StartsWith("mlp.experts.", StringComparison.Ordinal))
            {
                int dot = projName.IndexOf('.', 12);
                if (dot > 12 && int.TryParse(projName.AsSpan(12, dot - 12), out int e))
                    projName = $"mlp.experts.{(e + 1) % numExperts}{projName.AsSpan(dot)}";
            }
            return inner.GetLayerWeights(layerIndex, projName, region);
        }
        public void Dispose() { }   // the inner adapter is owned by the caller
    }

    /// <summary>Routed experts computed on the CPU so far.</summary>
    public long ExpertsComputed { get; private set; }

    /// <summary>Host wall time of the CPU legs (download, compute, upload), in microseconds.</summary>
    public long ComputeMicroseconds { get; private set; }

    /// <summary>GPU leg for multi-token calls (#1202), or null when the experts cannot be streamed.</summary>
    public CudaMoeExpertStream? Stream { get; set; }

    /// <summary>
    /// Runs the routed experts of one layer call on the CPU (inputs from <see cref="EnqueueDownload"/>, already complete) and
    /// queues the upload of their weighted sum to <paramref name="routedOutF32"/> on <paramref name="stream"/>.
    /// </summary>
    /// <param name="moe">The layer's CPU bundle (raw quant views into the mmap).</param>
    /// <param name="topkIdx">Host top-k expert ids <c>[seqLen, topK]</c>.</param>
    /// <param name="seqLen">Tokens in this call.</param>
    /// <param name="routedOutF32">Device F32 output <c>[seqLen, hidden]</c>; fully overwritten.</param>
    /// <param name="stream">Stream the upload is queued on.</param>
    /// <param name="lora">Adapter whose <c>mlp.experts.{j}.*</c> deltas the CPU leg adds (#2143), or null. Passed per call, never kept on this shared object: a replayed decode graph (<see cref="EnqueueRun"/>) always computes with no adapter.</param>
    /// <param name="loraLayer">Layer index <paramref name="lora"/> addresses.</param>
    public void Run(DotLLM.Models.Architectures.MoeLayerWeights moe, ReadOnlySpan<int> topkIdx, int seqLen, nint routedOutF32,
        nint stream, DotLLM.Core.Lora.ILoraAdapter? lora = null, int loraLayer = -1)
    {
        var rows = Compute(moe, topkIdx, seqLen, firstExpert: 0, out _, lora, loraLayer);
        fixed (float* p = rows)
            CudaDriverApi.cuMemcpyHtoDAsync_v2(routedOutF32, (nint)p, (nuint)((long)rows.Length * sizeof(float)), stream).ThrowOnError();
    }

    /// <summary>
    /// Graph-capturable <see cref="Run"/> (#1210): queues the CPU computation as a host function on <paramref name="stream"/>
    /// (it reads the top-k ids and inputs that <see cref="EnqueueDownload"/> and the caller's id copy queued before it) and
    /// the upload of its result after it, so the host never waits. The job stays registered until <see cref="ReleaseHostJobs"/>,
    /// because a captured graph keeps calling it; an exception in it is kept for <see cref="ThrowHostJobError"/>.
    /// </summary>
    /// <param name="moe">The layer's CPU bundle.</param>
    /// <param name="hostTopkIdx">Pinned host top-k ids <c>[seqLen, topK]</c>, filled by a copy queued before this call.</param>
    /// <param name="seqLen">Tokens in the call.</param>
    /// <param name="routedOutF32">Device F32 output <c>[seqLen, hidden]</c>; fully overwritten.</param>
    /// <param name="stream">The stream.</param>
    public void EnqueueRun(DotLLM.Models.Architectures.MoeLayerWeights moe, nint hostTopkIdx, int seqLen, nint routedOutF32,
        nint stream)
    {
        var handle = GCHandle.Alloc(new HostJob(this, moe, hostTopkIdx, seqLen));
        _hostJobs.Add(handle);
        CudaDriverApi.cuLaunchHostFunc(stream, (nint)(delegate* unmanaged<nint, void>)&RunHostJob, GCHandle.ToIntPtr(handle))
            .ThrowOnError();
        long rowFloats = (long)seqLen * moe.HiddenSize;
        CudaDriverApi.cuMemcpyHtoDAsync_v2(routedOutF32, (nint)(_host + rowFloats), (nuint)(rowFloats * sizeof(float)), stream)
            .ThrowOnError();
    }

    /// <summary>Frees the jobs <see cref="EnqueueRun"/> registered. No graph that calls them may be launched afterwards.</summary>
    public void ReleaseHostJobs()
    {
        foreach (var h in _hostJobs) h.Free();
        _hostJobs.Clear();
    }

    /// <summary>Rethrows (once) an exception a host job raised on the driver thread.</summary>
    public void ThrowHostJobError()
    {
        var e = Interlocked.Exchange(ref _hostJobError, null);
        if (e is not null)
            throw new InvalidOperationException("The CPU leg of a captured MoE decode failed.", e);
    }

    [UnmanagedCallersOnly]
    private static void RunHostJob(nint userData)
    {
        var job = (HostJob)GCHandle.FromIntPtr(userData).Target!;
        try
        {
            int total = job.SeqLen * job.Moe.NumExpertsPerTok;
            job.Owner.Compute(job.Moe, new ReadOnlySpan<int>((void*)job.HostTopkIdx, total), job.SeqLen, firstExpert: 0, out _);
        }
        catch (Exception e)
        {
            // Nothing may unwind into the driver; the caller rethrows after the stream synchronises.
            Interlocked.CompareExchange(ref job.Owner._hostJobError, e, null);
        }
    }

    private sealed record HostJob(CudaMoeHostExperts Owner, DotLLM.Models.Architectures.MoeLayerWeights Moe, nint HostTopkIdx,
        int SeqLen);

    /// <summary>
    /// Queues the copies of the call's expert input and top-k weights into pinned host memory on <paramref name="stream"/>;
    /// the caller synchronises once for these and the top-k ids. The previous call's upload from the same memory is ordered
    /// before them on the stream.
    /// </summary>
    public void EnqueueDownload(DotLLM.Models.Architectures.MoeLayerWeights moe, nint hiddenF32, nint topkWeightF32, int seqLen,
        nint stream)
    {
        long rowFloats = (long)seqLen * moe.HiddenSize;
        int total = seqLen * moe.NumExpertsPerTok;
        EnsureHost(2 * rowFloats + total, stream);
        CudaDriverApi.cuMemcpyDtoHAsync_v2((nint)_host, hiddenF32, (nuint)(rowFloats * sizeof(float)), stream).ThrowOnError();
        CudaDriverApi.cuMemcpyDtoHAsync_v2((nint)(_host + 2 * rowFloats), topkWeightF32, (nuint)((long)total * sizeof(float)),
            stream).ThrowOnError();
    }

    /// <summary>
    /// Runs the CPU leg of a split layer (#2292) concurrently with the host's GPU wave submission; <c>DOTLLM_CUDA_CPU_MOE_OVERLAP=0</c> keeps
    /// the serial order (waves submitted, then the CPU leg) for A/B. The CPU and GPU expert sets are disjoint and joined by one add after both,
    /// so submission order does not change a result bit.
    /// </summary>
    internal static bool OverlapEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_CUDA_CPU_MOE_OVERLAP") != "0";

    /// <summary>Test seam (mutants of the overlap's join, #2292), default none.</summary>
    internal enum OverlapMutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>The join returns without waiting: the add reads the rows before the CPU leg has written them.</summary>
        NoJoin,
        /// <summary>The join waits but the CPU part is dropped (zeroed).</summary>
        DropCpuPart,
        /// <summary>The leg starts after the GPU waves are submitted (the serial order, on the new thread): bit-identical, but no overlap.</summary>
        BeginAfterWaves,
        /// <summary>The caller's <c>finally</c> that joins the leg is deleted.</summary>
        NoFinally,
        /// <summary>The join drops the leg's exception instead of rethrowing it.</summary>
        SwallowLegError,
    }

    /// <summary>Test seam: the active overlap mutant.</summary>
    internal static OverlapMutant TestOverlapMutant { get; set; }

    /// <summary>Test seam: the leg thread sleeps this long before computing, so a join that does not wait is observable.</summary>
    internal static int TestLegDelayMs { get; set; }

    /// <summary>Test seam: receives <c>begin-compute</c>, <c>leg-start</c>, <c>leg-end</c>, <c>wave-begin</c>, <c>abandon-join</c> and <c>leg-error-logged</c>, from any thread.</summary>
    internal static Action<string>? TestTrace { get; set; }

    /// <summary>Test seam: the leg throws inside its thread.</summary>
    internal static bool TestLegThrow { get; set; }

    /// <summary>Test seam: the GPU side of a split layer throws after the leg has started.</summary>
    internal static bool TestGpuThrow { get; set; }

    internal static void Trace(string what) => TestTrace?.Invoke(what);

    private Thread? _legThread;
    private volatile bool _disposed;
    private readonly SemaphoreSlim _legGo = new(0), _legDone = new(0);
    private volatile bool _legShutdown;
    private bool _legPending;
    private Exception? _legError;
    private DotLLM.Models.Architectures.MoeLayerWeights? _legMoe;
    private nint _legTopk;
    private int _legSeqLen, _legFirst, _legAssignments;
    private bool[]? _legMask;

    /// <summary>Test mutant (#2292): a masked CPU leg ignores the mask and computes every expert, so the GPU's experts are counted twice.</summary>
    internal static bool TestMaskMutant { get; set; }
    private double _legMs;

    /// <summary>
    /// Starts <see cref="Compute"/> on the leg's own long-lived thread and returns at once. The inputs (<see cref="EnqueueDownload"/> and the top-k ids)
    /// must already be on the host. Pair with <see cref="EndCompute"/> before anything reads the rows or queues another download.
    /// </summary>
    /// <param name="moe">The layer's CPU bundle.</param>
    /// <param name="hostTopkIdx">Pinned host top-k ids.</param>
    /// <param name="topkCount">Number of ids at <paramref name="hostTopkIdx"/> the caller read (<c>seqLen * topK</c>); must equal what the leg derives.</param>
    /// <param name="seqLen">Tokens in the call.</param>
    /// <param name="firstExpert">First expert id the CPU leg owns (ignored when <paramref name="gpuMask"/> is given).</param>
    /// <param name="gpuMask">#2292: experts on the GPU leg (the CPU leg owns the rest); null = the id split at <paramref name="firstExpert"/>. Read by the leg thread until <see cref="EndCompute"/> or <see cref="AbandonCompute"/>: the caller must not change it before.</param>
    internal void BeginCompute(DotLLM.Models.Architectures.MoeLayerWeights moe, nint hostTopkIdx, int topkCount, int seqLen, int firstExpert, bool[]? gpuMask = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (topkCount != seqLen * moe.NumExpertsPerTok)
            throw new ArgumentException($"top-k id count {topkCount} != seqLen {seqLen} x topK {moe.NumExpertsPerTok}.", nameof(topkCount));
        AbandonCompute();
        _legThread ??= StartLegThread();
        _legMoe = moe; _legTopk = hostTopkIdx; _legSeqLen = seqLen; _legFirst = firstExpert; _legMask = gpuMask; _legError = null;
        _legPending = true;
        _legGo.Release();
        Trace("begin-compute");
    }

    private Thread StartLegThread()
    {
        var t = new Thread(() =>
        {
            while (true)
            {
                _legGo.Wait();
                if (_legShutdown) return;
                try
                {
                    if (TestLegDelayMs > 0) Thread.Sleep(TestLegDelayMs);
                    Trace("leg-start");
                    if (TestLegThrow) throw new InvalidOperationException("injected CPU-leg failure");
                    long t0 = Stopwatch.GetTimestamp();
                    var moe = _legMoe!;
                    Compute(moe, new ReadOnlySpan<int>((void*)_legTopk, _legSeqLen * moe.NumExpertsPerTok), _legSeqLen, _legFirst, out _legAssignments, gpuMask: _legMask);
                    _legMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    Trace("leg-end");
                }
                catch (Exception e) { _legError = e; }
                _legDone.Release();
            }
        }) { IsBackground = true, Name = "dotllm-cpu-moe-leg" };
        t.Start();
        return t;
    }

    /// <summary>Waits for <see cref="BeginCompute"/> and returns its rows (as <see cref="Compute"/>), the leg's own wall time and its assignment count. Rethrows the leg's exception.</summary>
    internal ReadOnlySpan<float> EndCompute(out double legMs, out int assignments)
    {
        if (!_legPending) throw new InvalidOperationException("No CPU-leg compute is running.");
        if (TestOverlapMutant != OverlapMutant.NoJoin)
        {
            _legDone.Wait();
            _legPending = false;
            var e = Interlocked.Exchange(ref _legError, null);
            if (e is not null && TestOverlapMutant != OverlapMutant.SwallowLegError)
                throw new InvalidOperationException("The CPU leg of a split MoE layer failed.", e);
        }
        legMs = _legMs; assignments = _legAssignments;
        long rowFloats = (long)_legSeqLen * _legMoe!.HiddenSize;
        if (TestOverlapMutant == OverlapMutant.DropCpuPart) new Span<float>(_host + rowFloats, (int)rowFloats).Clear();
        return new ReadOnlySpan<float>(_host + rowFloats, (int)rowFloats);
    }

    /// <summary>Joins a pending <see cref="BeginCompute"/> without using its rows (an exception unwinding the GPU side must not leave the leg writing buffers that are about to move).</summary>
    /// <remarks>A leg error that nobody will rethrow (the GPU side is already unwinding with its own exception) is logged once, not dropped.</remarks>
    internal void AbandonCompute()
    {
        if (!_legPending) return;
        _legDone.Wait();
        _legPending = false;
        if (Interlocked.Exchange(ref _legError, null) is { } e)
        {
            Console.Error.WriteLine($"dotllm: the CPU leg of a split MoE layer also failed while another error unwound the layer: {e}");
            Trace("leg-error-logged");
        }
    }

    /// <summary>
    /// Computes the weighted routed sum of the experts with id <c>&gt;= <paramref name="firstExpert"/></c> (or, with <paramref name="gpuMask"/>, of the
    /// experts the mask leaves off the GPU) on the CPU from the inputs <see cref="EnqueueDownload"/> fetched. Assignments to the GPU's experts contribute nothing.
    /// </summary>
    /// <returns>The host F32 rows <c>[seqLen, hidden]</c>, valid until the next call.</returns>
    public ReadOnlySpan<float> Compute(DotLLM.Models.Architectures.MoeLayerWeights moe, ReadOnlySpan<int> topkIdx, int seqLen,
        int firstExpert, out int assignments, DotLLM.Core.Lora.ILoraAdapter? lora = null, int loraLayer = -1, ReadOnlySpan<bool> gpuMask = default)
    {
        bool masked = !gpuMask.IsEmpty;
        if (masked && TestMaskMutant) { masked = false; firstExpert = 0; }   // test mutant: the leg ignores the mask and recomputes the GPU's experts too
        long t0 = Stopwatch.GetTimestamp();
        int hidden = moe.HiddenSize, k = moe.NumExpertsPerTok, numExperts = moe.NumExperts, inter = moe.IntermediateSize;
        if (lora is not null && TestLoraMutant != LoraMutant.None) lora = new MutatedAdapter(lora, TestLoraMutant, numExperts);
        int total = seqLen * k;
        long rowFloats = (long)seqLen * hidden;
        float* hIn = _host, hOut = _host + rowFloats, hW = _host + 2 * rowFloats;

        // Bucket the assignments per expert (ascending id), the layout ExecuteRoutedFromAssignments expects. The routine
        // skips zero weights in its final sum, so the GPU's assignments are zeroed rather than removed.
        Span<int> cursors = stackalloc int[numExperts + 1];
        Span<int> unique = stackalloc int[numExperts];
        int[] bucketBuf = System.Buffers.ArrayPool<int>.Shared.Rent(2 * total);
        try
        {
            Span<int> bucketTokens = bucketBuf.AsSpan(0, total), bucketSlots = bucketBuf.AsSpan(total, total);
            cursors.Clear();
            assignments = 0;
            for (int i = 0; i < total; i++)
            {
                int e = topkIdx[i];
                if (masked ? !gpuMask[e] : e >= firstExpert)
                {
                    cursors[e + 1]++;
                    assignments++;
                }
                else
                {
                    hW[i] = 0f;
                }
            }
            int uniqueCount = 0;
            for (int e = 0; e < numExperts; e++)
            {
                if (cursors[e + 1] > 0) unique[uniqueCount++] = e;
                cursors[e + 1] += cursors[e];
            }
            Span<int> fill = stackalloc int[numExperts];
            cursors[..numExperts].CopyTo(fill);
            for (int i = 0; i < total; i++)
            {
                int e = topkIdx[i];
                if (masked ? gpuMask[e] : e < firstExpert) continue;
                int pos = fill[e]++;
                bucketTokens[pos] = i / k;
                bucketSlots[pos] = i % k;
            }

            MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                hidden: new ReadOnlySpan<float>(hIn, (int)rowFloats),
                gateExpsRawBase: moe.GateExpsRaw, gateExpsQt: moe.GateExpsRawQt,
                gateExpsRowBytes: Dequantize.RowByteSize((long)inter * hidden, moe.GateExpsRawQt), gateExpsF32Ptrs: default,
                upExpsRawBase: moe.UpExpsRaw, upExpsQt: moe.UpExpsRawQt,
                upExpsRowBytes: Dequantize.RowByteSize((long)inter * hidden, moe.UpExpsRawQt), upExpsF32Ptrs: default,
                downExpsRawBase: moe.DownExpsRaw, downExpsQt: moe.DownExpsRawQt,
                downExpsRowBytes: Dequantize.RowByteSize((long)hidden * inter, moe.DownExpsRawQt), downExpsF32Ptrs: default,
                assignExpert: topkIdx[..total], assignWeight: new ReadOnlySpan<float>(hW, total),
                bucketCursors: cursors, bucketTokens: bucketTokens, bucketSlots: bucketSlots,
                uniqueExperts: unique, uniqueExpertCount: uniqueCount,
                output: new Span<float>(hOut, (int)rowFloats),
                numExperts: numExperts, numExpertsPerTok: k, hiddenSize: hidden, intermediateSize: inter, seqLen: seqLen,
                sharedGateProj: default, sharedUpProj: default, sharedDownProj: default,
                sharedIntermediateSize: 0, sharedExpertGate: default,
                loraAdapter: lora, loraLayer: loraLayer,
                threadPool: _pool,
                packedLegacyExperts: _packedLegacyExperts);
            ExpertsComputed += uniqueCount;
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(bucketBuf);
        }

        ComputeMicroseconds += (long)Stopwatch.GetElapsedTime(t0).TotalMicroseconds;
        return new ReadOnlySpan<float>(hOut, (int)rowFloats);
    }

    // Pinned, so the copies in and out are asynchronous. Activations only ([hidden rows | routed rows | top-k weights]).
    private void EnsureHost(long floats, nint stream)
    {
        if (_hostFloats >= floats) return;
        if (_host != null)
        {
            CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();   // the last upload may still read the old buffer
            CudaDriverApi.cuMemFreeHost((nint)_host);
        }
        long cap = Math.Max(floats, 2 * _hostFloats);
        CudaDriverApi.cuMemHostAlloc(out nint p, (nuint)(cap * sizeof(float)), 0).ThrowOnError();
        _host = (float*)p;
        _hostFloats = cap;
        Generation++;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_legThread is not null)
        {
            AbandonCompute();
            _legShutdown = true;
            _legGo.Release();
            _legThread.Join();
            _legThread = null;
        }
        _legGo.Dispose();
        _legDone.Dispose();
        ReleaseHostJobs();
        Stream?.Dispose();
        Stream = null;
        _pool?.Dispose();
        if (_host != null) CudaDriverApi.cuMemFreeHost((nint)_host);
        _host = null;
        _hostFloats = 0;
    }
}
