using System.Collections.Concurrent;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Vulkan;

/// <summary>
/// Two-device Vulkan pipeline-parallel transformer (layer-spanning): layers <c>[0..SplitLayer)</c> run on
/// the first Vulkan device and layers <c>[SplitLayer..L)</c> plus the final norm + LM head on the second.
/// The hidden state crosses the boundary device0 → host (FP32) → device1, reusing
/// <see cref="VulkanTransformerModel.DownloadHiddenState"/> and the resume-from-hidden
/// <c>ForwardFromHidden</c> entry — so a model can span more VRAM than any single device holds.
/// </summary>
/// <remarks>
/// <para>
/// The two stages are independent <see cref="VulkanTransformerModel"/> instances; stage 1 is built with a
/// <c>firstLayer</c> layer-window so it holds only its slice of device weights. Both stages share one
/// host-side <see cref="TransformerWeights"/> (its <c>Dispose</c> is idempotent, so disposing both stages
/// is safe). This is the Vulkan→Vulkan analogue of <c>HybridVulkanCudaTransformerModel</c> (Vulkan→CUDA).
/// </para>
/// <para>
/// M-scope: standard causal forward (no diffusion). <c>ForwardBatch</c> uses the default per-request
/// loop — micro-batched pipeline overlap (hiding the handoff latency) is follow-up work.
/// </para>
/// </remarks>
public sealed unsafe class VulkanPipelineTransformerModel : IModel
{
    private readonly VulkanTransformerModel _stage0; // layers [0..SplitLayer)
    private readonly VulkanTransformerModel _stage1; // layers [SplitLayer..L) + final norm + LM head
    private readonly int _splitLayer;
    // The shared host TransformerWeights is kept rooted (and disposed) by the two stage models, so this
    // class holds no reference to it. _gguf is owned only by the LoadFromGguf path.
    private readonly GgufFile? _gguf;
    private readonly VulkanDevice? _ownedDevice0;
    private readonly VulkanDevice? _ownedDevice1;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _stage0.ComputeMemoryBytes + _stage1.ComputeMemoryBytes;

    /// <summary>Global layer index at which the second pipeline stage begins.</summary>
    public int SplitLayer => _splitLayer;

    private VulkanPipelineTransformerModel(
        ModelConfig config, VulkanTransformerModel stage0, VulkanTransformerModel stage1, int splitLayer,
        GgufFile? gguf, VulkanDevice? ownedDevice0, VulkanDevice? ownedDevice1)
    {
        Config = config;
        _stage0 = stage0;
        _stage1 = stage1;
        _splitLayer = splitLayer;
        _gguf = gguf;
        _ownedDevice0 = ownedDevice0;
        _ownedDevice1 = ownedDevice1;
    }

    /// <summary>
    /// Builds a pipeline model over two caller-owned devices from pre-built CPU weights (the device weights
    /// are uploaded per-stage as the windows <c>[0..splitLayer)</c> and <c>[splitLayer..L)</c>). Neither the
    /// devices nor <paramref name="cpuWeights"/> are disposed by this model — the caller owns them.
    /// </summary>
    internal static VulkanPipelineTransformerModel BuildFromPrebuiltWeights(
        VulkanDevice device0, VulkanDevice device1, ModelConfig config,
        TransformerWeights cpuWeights, int splitLayer, string spvDir)
    {
        ArgumentNullException.ThrowIfNull(device0);
        ArgumentNullException.ThrowIfNull(device1);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(cpuWeights);
        ArgumentNullException.ThrowIfNull(spvDir);
        ValidateSplit(splitLayer, config.NumLayers);

        var (stage0, stage1) = BuildStages(device0, device1, config, cpuWeights, splitLayer, spvDir);
        return new VulkanPipelineTransformerModel(
            config, stage0, stage1, splitLayer, gguf: null, ownedDevice0: null, ownedDevice1: null);
    }

    /// <summary>
    /// Loads a two-device pipeline model from an opened GGUF, binding stage 0 to physical Vulkan device
    /// <paramref name="device0Index"/> and stage 1 to <paramref name="device1Index"/>. This model owns the
    /// two devices (disposed with it); the caller owns <paramref name="gguf"/> only until this returns —
    /// thereafter the model holds it alive for the weights' mmap and disposes it.
    /// </summary>
    public static VulkanPipelineTransformerModel LoadFromGguf(
        GgufFile gguf, ModelConfig config, int splitLayer,
        int device0Index, int device1Index, string? spvDir = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        ValidateSplit(splitLayer, config.NumLayers);
        // Refuse unsupported architectures (e.g. gpt-oss, #480) before creating devices and reading
        // every host weight; each stage's BuildFromPrebuiltWeights would refuse too, but only after that.
        config = VulkanTransformerModel.NormalizeMlaCacheForVulkan(config);
        VulkanTransformerModel.RejectUnsupportedArchitecture(config);
        // CreateKvCache below builds per-stage plain GQA caches; an MLA model needs MlaVulkanKvCache and
        // would silently run its cacheless branch (decode after prefill is garbage, #742).
        if (config.MlaConfig is not null)
            throw new NotSupportedException(
                "MLA models (DeepSeek-V2/V3, GLM-4.7-Flash) are not supported by the Vulkan dual-device pipeline: "
                + "it has no pipelined MLA KV cache. Use a single Vulkan device or the CPU backend.");
        spvDir ??= Path.Combine(AppContext.BaseDirectory, "spv");

        VulkanDevice? device0 = null, device1 = null;
        TransformerWeights? cpuWeights = null;
        try
        {
            device0 = VulkanDevice.Create(device0Index);
            device1 = VulkanDevice.Create(device1Index);
            cpuWeights = TransformerWeights.LoadFromGguf(gguf, config); // shared host weights for both stages
            var (stage0, stage1) = BuildStages(device0, device1, config, cpuWeights, splitLayer, spvDir);
            return new VulkanPipelineTransformerModel(
                config, stage0, stage1, splitLayer, gguf, device0, device1);
        }
        catch
        {
            cpuWeights?.Dispose();
            device1?.Dispose();
            device0?.Dispose();
            throw;
        }
    }

    private static (VulkanTransformerModel Stage0, VulkanTransformerModel Stage1) BuildStages(
        VulkanDevice device0, VulkanDevice device1, ModelConfig config,
        TransformerWeights cpuWeights, int splitLayer, string spvDir)
    {
        // Each stage is a self-consistent model whose NumLayers is its window size; device weights are
        // uploaded for [0..splitLayer) and [splitLayer..L) respectively. Stage 1 carries firstLayer so its
        // CPU-side per-layer lookups index the right global layer (see VulkanTransformerModel._firstLayer).
        // VRAM trim: stage 0 is headless (its logits are discarded — only the hidden state crosses the
        // boundary), so it skips the final-norm/LM-head upload AND the per-token LM-head matmul; stage 1
        // is only ever seeded via ForwardFromHidden, so it skips the F32 token-embedding table (often the
        // single largest buffer — vocab × hidden × 4 bytes).
        var cfg0 = config with { NumLayers = splitLayer };
        var cfg1 = config with { NumLayers = config.NumLayers - splitLayer };
        VulkanTransformerModel? stage0 = null;
        try
        {
            stage0 = VulkanTransformerModel.BuildFromPrebuiltWeights(
                device0, cfg0, cpuWeights, spvDir, firstLayer: 0, headless: true);
            var stage1 = VulkanTransformerModel.BuildFromPrebuiltWeights(
                device1, cfg1, cpuWeights, spvDir, firstLayer: splitLayer, skipTokenEmbed: true);
            return (stage0, stage1);
        }
        catch
        {
            stage0?.Dispose();
            throw;
        }
    }

    private static void ValidateSplit(int splitLayer, int numLayers)
    {
        if (splitLayer <= 0 || splitLayer >= numLayers)
            throw new ArgumentOutOfRangeException(nameof(splitLayer),
                $"splitLayer must be between 1 and {numLayers - 1}; use VulkanTransformerModel for a single device.");
    }

    /// <summary>Creates a composite KV-cache: stage-0 layers on device 0, stage-1 layers on device 1.</summary>
    public IKvCache CreateKvCache(int maxSeqLen)
    {
        VulkanKvCache? kv0 = null;
        try
        {
            kv0 = _stage0.CreateKvCache(maxSeqLen);
            var kv1 = _stage1.CreateKvCache(maxSeqLen);
            return new VulkanPipelineKvCache(kv0, kv1, _splitLayer);
        }
        catch
        {
            kv0?.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    /// <remarks>Stage 1 runs the LM head, so its row limit is the pipeline's (#2030).</remarks>
    public int MaxAllRowLogitsLength => _stage1.MaxAllRowLogitsLength;

    /// <inheritdoc/>
    public bool TrySetAllRowLogitsLimit(int maxSeqLen) => _stage1.TrySetAllRowLogitsLimit(maxSeqLen);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <inheritdoc/>
    /// <remarks>
    /// Stage 0 (embedding + layers <c>[0..SplitLayer)</c>) runs on device 0; its hidden state is downloaded
    /// to host FP32 and fed to stage 1 (layers <c>[SplitLayer..L)</c> + final norm + LM head) on device 1
    /// via <c>ForwardFromHidden</c>. A <see cref="VulkanPipelineKvCache"/> supplies each stage's device-local
    /// KV-cache; pass null for a cacheless prefill.
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => ForwardCore(tokenIds, positions, deviceId, kvCache, null, null);

    /// <summary>Test seam: sets the model-site mutant on both stages (#2333).</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { set { _stage0.ModelSiteMutant = value; _stage1.ModelSiteMutant = value; } }

    /// <summary>Embedding / head delta chains recorded per stage (proof hook, #2333): the embedding runs on stage 0 only, the head on stage 1 only.</summary>
    internal ((long Embedding, long Head) Stage0, (long Embedding, long Head) Stage1) ModelSiteApplied => (_stage0.ModelSiteApplied, _stage1.ModelSiteApplied);

    /// <inheritdoc/>
    /// <remarks>Class-level capability; a stage whose architecture has no hook (Gemma 4) refuses the adapter at <see cref="RequireAdapterAcceptable"/>.</remarks>
    public bool SupportsRuntimeLora => true;

    // Each stage sees the adapter through a window of ITS layers (stage-local indices); its device uploads and caches the factors it needs (#2143). Windows and the
    // admission verdict are cached per adapter in a weak table (thread-safe; admission never writes forward state).
    private DotLLM.Core.Lora.LoraLayerWindows? _loraWindows;
    private DotLLM.Core.Lora.LoraLayerWindows LoraWindows => Volatile.Read(ref _loraWindows) ?? InitLoraWindows();   // no delegate per access

    private DotLLM.Core.Lora.LoraLayerWindows InitLoraWindows()
    {
        Interlocked.CompareExchange(ref _loraWindows, new DotLLM.Core.Lora.LoraLayerWindows(0, _splitLayer, Config.NumLayers), null);
        return _loraWindows!;
    }

    /// <summary>
    /// The site names this host's admission can accept (#2215): each stage is a <see cref="VulkanTransformerModel"/> that admits and uploads its window under its own
    /// contract, so the pipeline's set and contract are its stages'.
    /// </summary>
    internal static readonly string[] VulkanLoraSiteNames = VulkanTransformerModel.VulkanLoraSiteNames;

    /// <summary>True when <paramref name="proj"/> is one of <see cref="VulkanLoraSiteNames"/> (any expert index).</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => VulkanTransformerModel.IsVulkanLoraSiteName(proj);

    /// <summary>The uploader contract the stages use (#2215).</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = VulkanTransformerModel.LoraSiteContract;
    /// <inheritdoc/>
    /// <remarks>#2143: hands each adapter the registry released (watched by root when it was admitted) to this host's release, which queues the free of every device copy of
    /// it (any view) for that device's forward thread; the copies go at the device's next adapter forward. Also runs at every admission. Thread-safe.</remarks>
    public void DrainReleasedLoraAdapters()
    {
        if (LoraWindows.HasReleased) LoraWindows.DrainReleased(ReleaseAdapter);
    }

    /// <inheritdoc/>
    /// <remarks>Read-only and cached per adapter: each stage's per-site check of its window (with the stage's global layer offset for per-layer shapes).</remarks>
    public void RequireAdapterAcceptable(DotLLM.Core.Lora.ILoraAdapter adapter)
    {
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) DotLLM.Core.Lora.LoraModelSites.Require(adapter, nameof(VulkanPipelineTransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2333: a DoRA magnitude on a model site is refused by site name; the first stage embeds, the last runs the head
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(VulkanPipelineTransformerModel), VulkanModelSiteSupport.BothDora);   // #2171: first, so it names DoRA before anything reads the model
        DrainReleasedLoraAdapters();   // #2143: adapters the registry released since (LoraAdapterLifetime); queues the frees only, so any thread
        if (LoraWindows.IsAdmitted(adapter)) return;   // the decode hot path: one table lookup
        LoraWindows.Admit(adapter, w =>
        {
            _stage0.RequireAdapterAcceptable(w[0]);
            _stage1.RequireAdapterAcceptable(w[1]);
        });
    }

    /// <inheritdoc/>
    /// <remarks>Both stages' factors are uploaded (and their scratch sized) before stage 0 runs: a refusal leaves both devices' KV untouched.</remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache);
        RequireAdapterAcceptable(adapter);
        var applied = DotLLM.Core.Lora.KvAdapterOwnership.Applied(adapter);   // a zero-scale adapter is the base model's cache owner (#2359)
        if (!LoraOwnershipGuardDisabled) DotLLM.Core.Lora.KvAdapterOwnership.Require(kvCache, applied, positions);   // before either stage uploads anything
        var w = LoraWindows.Applied(adapter);   // null where the adapter has no entry on a stage's layers: that stage runs its base path
        if (w[0] is { } w0) _stage0.PrepareAdapter(w0, tokenIds.Length);
        if (w[1] is { } w1) _stage1.PrepareAdapter(w1, tokenIds.Length);
        return ForwardCore(tokenIds, positions, deviceId, kvCache, w[0], w[1], applied);   // the owner is an argument: a split host holds no adapter field
    }

    /// <summary>
    /// Frees both stages' uploads of <paramref name="adapter"/> (any view; matched by <see cref="DotLLM.Core.Lora.LoraAdapterIdentity.Root"/>) at their next adapter
    /// forward. Any thread. The hook for the registry's release notification (#2175).
    /// </summary>
    /// <param name="adapter">The released adapter.</param>
    internal void ReleaseAdapter(DotLLM.Core.Lora.ILoraAdapter adapter)
    {
        _stage0.ReleaseAdapterUploads(adapter);
        _stage1.ReleaseAdapterUploads(adapter);
    }

    /// <summary>Test seam (#2359 mutant): turns the KV-cache adapter-ownership guard off, on the pipeline and on both stages (each stage binds its own cache too).</summary>
    internal bool LoraOwnershipGuardDisabled
    {
        get => _guardDisabled;
        set { _guardDisabled = value; _stage0.LoraOwnershipGuardDisabled = value; _stage1.LoraOwnershipGuardDisabled = value; }
    }
    private bool _guardDisabled;

    private ITensor ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
        DotLLM.Core.Lora.ILoraAdapter? window0, DotLLM.Core.Lora.ILoraAdapter? window1, DotLLM.Core.Lora.ILoraAdapter? owner = null)
    {
        if (tokenIds.Length != positions.Length)
            throw new ArgumentException("tokenIds and positions must have the same length.");
        var pipeline = kvCache as VulkanPipelineKvCache;
        if (kvCache is not null && pipeline is null)
            throw new ArgumentException(
                $"Expected a {nameof(VulkanPipelineKvCache)} from {nameof(CreateKvCache)}, got {kvCache.GetType().Name}.",
                nameof(kvCache));

        // #2359: the pipeline cache holds adapter-dependent K/V on both stages: bound to the adapter that wrote it before either stage touches it (position 0 rebinds).
        if (!LoraOwnershipGuardDisabled) DotLLM.Core.Lora.KvAdapterOwnership.Bind(pipeline, owner, positions);

        int seqLen = tokenIds.Length;

        // Stage 0 on device 0: embedding + layers [0..SplitLayer). Discard its (head-less here) logits; the
        // hidden state is what crosses the boundary.
        using (var _ = window0 is null
            ? _stage0.Forward(tokenIds, positions, deviceId: 0, pipeline?.Stage0)
            : _stage0.Forward(tokenIds, positions, deviceId: 0, pipeline?.Stage0, window0)) { }
        using ITensor hidden = _stage0.DownloadHiddenState(seqLen); // device0 → host FP32

        // Stage 1 on device 1: resume from the host hidden rows, run layers [SplitLayer..L) + norm + LM head.
        var hiddenRows = new ReadOnlySpan<float>((void*)hidden.DataPointer, seqLen * Config.HiddenSize);
        return _stage1.ForwardFromHidden(hiddenRows, positions, pipeline?.Stage1, window1); // host → device1
    }

    /// <summary>
    /// Pipelined batched forward over <paramref name="requests"/> independent sequences, overlapping the
    /// two devices: a stage-0 producer thread runs each sequence's <c>[0..split)</c> layers on device 0 and
    /// hands its hidden state to a bounded queue, while this (consumer) thread runs the <c>[split..L)</c>
    /// layers + head on device 1. So while device 1 finishes sequence <c>i-1</c>, device 0 is already
    /// computing sequence <c>i</c> — turning the serial stage0→stage1 latency into <c>max(Σstage0, Σstage1)</c>
    /// plus one stage of fill. Each request carries its own <see cref="VulkanPipelineKvCache"/>; stage-0 and
    /// stage-1 caches live on different devices and are touched by different threads, so there is no sharing.
    /// <paramref name="deviceId"/> is ignored (placement is fixed by the two stages). <c>requests.Count == 1</c>
    /// degenerates to the serial <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>.
    /// </summary>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        int n = requests.Count;
        if (n == 0) return [];
        // Every request carries its own adapter (#2143): admit them all and upload every window on its stage (scratch sized for its rows) before any stage runs and
        // before the producer / consumer threads start, so a refusal never leaves earlier requests advanced and no upload races a running stage.
        // Each stage pins the whole batch's windows, so one request's upload never evicts another's under memory pressure (#2131 LRU eviction).
        // #2359: every cache of the batch must be continuable by its request before any stage runs (a refusal leaves every cache as it was); each is bound as its request starts.
        if (!LoraOwnershipGuardDisabled) DotLLM.Core.Lora.KvAdapterOwnership.RequireBatch(requests);
        HashSet<DotLLM.Core.Lora.ILoraAdapter>? keep0 = null, keep1 = null;
        for (int i = 0; i < n; i++)
            if (requests[i].Adapter is { } requestAdapter)
            {
                RequireAdapterAcceptable(requestAdapter);
                var rw = LoraWindows.Applied(requestAdapter);
                if (rw[0] is { } w0) (keep0 ??= new(ReferenceEqualityComparer.Instance)).Add(w0);
                if (rw[1] is { } w1) (keep1 ??= new(ReferenceEqualityComparer.Instance)).Add(w1);
            }
        for (int i = 0; i < n; i++)
            if (requests[i].Adapter is { } requestAdapter)
            {
                var rw = LoraWindows.Applied(requestAdapter);
                if (rw[0] is { } w0) _stage0.PrepareAdapter(w0, requests[i].TokenIds.Length, keep0);
                if (rw[1] is { } w1) _stage1.PrepareAdapter(w1, requests[i].TokenIds.Length, keep1);
            }
        var results = new ITensor[n];
        if (n == 1)
        {
            var r = requests[0];
            results[0] = Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter);
            return results;
        }

        if (!LoraOwnershipGuardDisabled) DotLLM.Core.Lora.KvAdapterOwnership.BindBatch(requests);   // #2359: the batch was admitted above; every pipeline cache now belongs to its request's adapter

        // Bounded queue (depth ~2) gives backpressure so the stage-0 producer runs at most a couple of
        // sequences ahead of stage-1. CancellationToken lets a consumer failure unblock a producer parked
        // on Add() rather than leaking the thread.
        using var queue = new BlockingCollection<HandoffItem>(boundedCapacity: 2);
        using var cts = new System.Threading.CancellationTokenSource();
        Exception? producerError = null;

        var producer = new System.Threading.Thread(() =>
        {
            try
            {
                for (int i = 0; i < n; i++)
                {
                    var req = requests[i];
                    var pipeline = req.KvCache as VulkanPipelineKvCache;
                    int seqLen = req.TokenIds.Length;
                    // Stage 0 on device 0, then copy the hidden state into a managed array so device 0 can
                    // immediately reuse its HiddenState buffer for sequence i+1.
                    var win = req.Adapter is { } ra ? LoraWindows.Applied(ra) : null;
                    using (var _ = win is null
                        ? _stage0.Forward(req.TokenIds.Span, req.Positions.Span, deviceId: 0, pipeline?.Stage0)
                        : _stage0.Forward(req.TokenIds.Span, req.Positions.Span, deviceId: 0, pipeline?.Stage0, win[0])) { }
                    float[] rows = new float[seqLen * Config.HiddenSize];
                    using (ITensor h = _stage0.DownloadHiddenState(seqLen))
                        new ReadOnlySpan<float>((void*)h.DataPointer, rows.Length).CopyTo(rows);
                    queue.Add(new HandoffItem(i, rows, req.Positions, win?[1]), cts.Token);
                }
            }
            catch (OperationCanceledException) { /* consumer bailed — stop quietly */ }
            catch (Exception ex) { producerError = ex; }
            finally { queue.CompleteAdding(); }
        })
        { IsBackground = true, Name = "vk-pipeline-stage0" };

        producer.Start();
        try
        {
            foreach (HandoffItem item in queue.GetConsumingEnumerable())
            {
                var req = requests[item.Index];
                var pipeline = req.KvCache as VulkanPipelineKvCache;
                results[item.Index] = _stage1.ForwardFromHidden(item.Hidden, item.Positions.Span, pipeline?.Stage1, item.Window1);
            }
        }
        catch
        {
            cts.Cancel(); // unblock the producer if it is parked on a full queue
            throw;
        }
        finally
        {
            producer.Join();
        }

        if (producerError is not null)
            throw new InvalidOperationException("Pipeline stage-0 (device 0) failed during ForwardBatch.", producerError);
        return results;
    }

    private readonly record struct HandoffItem(int Index, float[] Hidden, ReadOnlyMemory<int> Positions, DotLLM.Core.Lora.ILoraAdapter? Window1);

    /// <inheritdoc/>
    public void Dispose()
    {
        // Each stage's Dispose disposes the shared _cpuWeights; TransformerWeights.Dispose is idempotent,
        // so the second call is a no-op (and any caller that owns the weights in the prebuilt path can
        // still dispose them safely).
        _stage1.Dispose();
        _stage0.Dispose();
        _ownedDevice1?.Dispose();
        _ownedDevice0?.Dispose();
        _gguf?.Dispose();
    }
}
