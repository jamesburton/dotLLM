using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan;

/// <summary>
/// Per-layer device-resident weight buffers for the Qwen3MoeHybrid model. Mirrors
/// <see cref="VulkanNemotronHWeights"/> in policy (Q8_0 / Q4_K / Q5_K / Q6_K /
/// F16 / BF16 kept native when contraction-axis aligned; everything else
/// dequantised to F32 at upload), but with the GDN / full-attention sub-layer
/// split that Qwen3MoeHybrid imposes.
/// </summary>
/// <remarks>
/// Routed MoE expert weights are NOT uploaded here — they are too large at
/// Qwen3.6-35B-A3B scale (~120 GB if fully dequantised on-device) and are
/// streamed per-layer per forward by <see cref="VulkanQwen3MoeMoeUpload"/>.
/// The CPU-side <see cref="MoeLayerWeights"/> retain the raw quant view that
/// the streamer dequantises on demand.
/// </remarks>
internal sealed class VulkanQwen3MoeHybridWeights : IDisposable
{
    /// <summary>Host-readable base tables for the model-site DoRA <c>g</c> (#2333 phase 2): the embedding table and the LM-head weight, kept alive by the loaded model's mapping.</summary>
    internal ModelSiteTable? SiteEmbedTable { get; set; }

    /// <inheritdoc cref="SiteEmbedTable"/>
    internal ModelSiteTable? SiteHeadTable { get; set; }

    /// <summary>Per-GDN-layer weight buffers (token-mixing sub-layer).</summary>
    internal readonly struct GdnLayerBuffers
    {
        public readonly VulkanDevice.Buffer QkvWeight;
        public readonly VulkanDevice.Buffer GateWeight;
        public readonly VulkanDevice.Buffer AlphaWeight;
        public readonly VulkanDevice.Buffer BetaWeight;
        public readonly VulkanDevice.Buffer Conv1dWeight;
        public readonly VulkanDevice.Buffer Conv1dBias;
        public readonly VulkanDevice.Buffer SsmNormWeight;
        public readonly VulkanDevice.Buffer OutWeight;

        public readonly QuantizationType QkvDeviceQuantType;
        public readonly QuantizationType GateDeviceQuantType;
        public readonly QuantizationType AlphaDeviceQuantType;
        public readonly QuantizationType BetaDeviceQuantType;
        public readonly QuantizationType OutDeviceQuantType;

        public readonly int QkvInputDim, QkvOutputDim;
        public readonly int GateInputDim, GateOutputDim;
        public readonly int AlphaInputDim, AlphaOutputDim;
        public readonly int BetaInputDim, BetaOutputDim;
        public readonly int OutInputDim, OutOutputDim;

        // Device-resident A and dt_bias vectors fed to the gdn_decay_f32 shader:
        // g[t, vh] = exp(softplus(alpha[t, vh] + DtBiasDevice[vh]) * ADevice[vh]).
        // Both are tiny (nVHead floats — 64 bytes at qwen35moe) but uploaded
        // once at model load so the GDN forward stays fully GPU-resident.
        // The host-side originals are also kept for tests / fallback diagnostics.
        public readonly VulkanDevice.Buffer ADevice;
        public readonly VulkanDevice.Buffer DtBiasDevice;
        public readonly float[] AHost;
        public readonly float[] DtBiasHost;

        public GdnLayerBuffers(
            VulkanDevice.Buffer qkv, QuantizationType qkvQt, int qkvK, int qkvM,
            VulkanDevice.Buffer gate, QuantizationType gateQt, int gateK, int gateM,
            VulkanDevice.Buffer alpha, QuantizationType alphaQt, int alphaK, int alphaM,
            VulkanDevice.Buffer beta, QuantizationType betaQt, int betaK, int betaM,
            VulkanDevice.Buffer conv1dWeight, VulkanDevice.Buffer conv1dBias,
            VulkanDevice.Buffer ssmNormWeight,
            VulkanDevice.Buffer outWeight, QuantizationType outQt, int outK, int outM,
            VulkanDevice.Buffer aDevice, VulkanDevice.Buffer dtBiasDevice,
            float[] aHost, float[] dtBiasHost)
        {
            QkvWeight = qkv; QkvDeviceQuantType = qkvQt; QkvInputDim = qkvK; QkvOutputDim = qkvM;
            GateWeight = gate; GateDeviceQuantType = gateQt; GateInputDim = gateK; GateOutputDim = gateM;
            AlphaWeight = alpha; AlphaDeviceQuantType = alphaQt; AlphaInputDim = alphaK; AlphaOutputDim = alphaM;
            BetaWeight = beta; BetaDeviceQuantType = betaQt; BetaInputDim = betaK; BetaOutputDim = betaM;
            Conv1dWeight = conv1dWeight; Conv1dBias = conv1dBias;
            SsmNormWeight = ssmNormWeight;
            OutWeight = outWeight; OutDeviceQuantType = outQt; OutInputDim = outK; OutOutputDim = outM;
            ADevice = aDevice; DtBiasDevice = dtBiasDevice;
            AHost = aHost; DtBiasHost = dtBiasHost;
        }

        public void Dispose()
        {
            QkvWeight.Dispose();
            GateWeight.Dispose();
            AlphaWeight.Dispose();
            BetaWeight.Dispose();
            Conv1dWeight.Dispose();
            Conv1dBias.Dispose();
            SsmNormWeight.Dispose();
            OutWeight.Dispose();
            ADevice.Dispose();
            DtBiasDevice.Dispose();
        }
    }

    /// <summary>Per-full-attention-layer weight buffers.</summary>
    internal readonly struct FullAttnLayerBuffers
    {
        public readonly VulkanDevice.Buffer QWeight;   // fused Q+Gate
        public readonly VulkanDevice.Buffer KWeight;
        public readonly VulkanDevice.Buffer VWeight;
        public readonly VulkanDevice.Buffer OWeight;
        public readonly VulkanDevice.Buffer QNormWeight;
        public readonly VulkanDevice.Buffer KNormWeight;
        public readonly QuantizationType QDeviceQuantType;
        public readonly QuantizationType KDeviceQuantType;
        public readonly QuantizationType VDeviceQuantType;
        public readonly QuantizationType ODeviceQuantType;
        public readonly int QInputDim, QOutputDim;
        public readonly int KInputDim, KOutputDim;
        public readonly int VInputDim, VOutputDim;
        public readonly int OInputDim, OOutputDim;
        public readonly int NumKvHeads;

        public FullAttnLayerBuffers(
            VulkanDevice.Buffer q, QuantizationType qQt, int qK, int qM,
            VulkanDevice.Buffer k, QuantizationType kQt, int kK, int kM,
            VulkanDevice.Buffer v, QuantizationType vQt, int vK, int vM,
            VulkanDevice.Buffer o, QuantizationType oQt, int oK, int oM,
            VulkanDevice.Buffer qNorm, VulkanDevice.Buffer kNorm,
            int numKvHeads)
        {
            QWeight = q; QDeviceQuantType = qQt; QInputDim = qK; QOutputDim = qM;
            KWeight = k; KDeviceQuantType = kQt; KInputDim = kK; KOutputDim = kM;
            VWeight = v; VDeviceQuantType = vQt; VInputDim = vK; VOutputDim = vM;
            OWeight = o; ODeviceQuantType = oQt; OInputDim = oK; OOutputDim = oM;
            QNormWeight = qNorm; KNormWeight = kNorm;
            NumKvHeads = numKvHeads;
        }

        public void Dispose()
        {
            QWeight.Dispose(); KWeight.Dispose(); VWeight.Dispose(); OWeight.Dispose();
            QNormWeight.Dispose(); KNormWeight.Dispose();
        }
    }

    internal readonly struct LayerBuffers
    {
        public readonly VulkanDevice.Buffer AttnNormWeight;
        public readonly VulkanDevice.Buffer PostAttnNormWeight;
        public readonly HybridLayerKind Kind;
        public readonly GdnLayerBuffers? Gdn;
        public readonly FullAttnLayerBuffers? Attention;

        public LayerBuffers(
            VulkanDevice.Buffer attnNorm, VulkanDevice.Buffer postAttnNorm,
            HybridLayerKind kind, GdnLayerBuffers? gdn, FullAttnLayerBuffers? attn)
        {
            AttnNormWeight = attnNorm; PostAttnNormWeight = postAttnNorm;
            Kind = kind; Gdn = gdn; Attention = attn;
        }

        public void Dispose()
        {
            AttnNormWeight.Dispose();
            PostAttnNormWeight.Dispose();
            Gdn?.Dispose();
            Attention?.Dispose();
        }
    }

    private readonly LayerBuffers[] _layers;
    public LayerBuffers[] Layers => _layers;

    /// <summary>Widened F32 token-embedding table as row chunks (#778; one chunk when it fits).</summary>
    public VulkanChunkedRowTable TokenEmbeddingRows { get; }
    public VulkanDevice.Buffer OutputNormWeight { get; }
    public VulkanDevice.Buffer OutputWeight { get; }
    public QuantizationType OutputDeviceQuantType { get; }
    public int OutputOutputDim { get; }
    public int OutputInputDim { get; }

    public long AllocatedBytes { get; }

    private VulkanQwen3MoeHybridWeights(
        LayerBuffers[] layers,
        VulkanChunkedRowTable tokenEmbedding,
        VulkanDevice.Buffer outputNormWeight,
        VulkanDevice.Buffer outputWeight, QuantizationType outputQt,
        int outputOutputDim, int outputInputDim,
        long allocatedBytes)
    {
        _layers = layers;
        TokenEmbeddingRows = tokenEmbedding;
        OutputNormWeight = outputNormWeight;
        OutputWeight = outputWeight;
        OutputDeviceQuantType = outputQt;
        OutputOutputDim = outputOutputDim;
        OutputInputDim = outputInputDim;
        AllocatedBytes = allocatedBytes;
    }

    /// <summary>
    /// Uploads token-mixing weights (norms, GDN per-layer, full-attn per-layer)
    /// plus the global token embedding and LM head. Routed MoE expert banks are
    /// handled separately by <see cref="VulkanQwen3MoeMoeUpload"/>.
    /// </summary>
    public static VulkanQwen3MoeHybridWeights Upload(
        VulkanDevice device,
        ModelConfig config,
        Qwen3MoeLayerWeights[] cpuLayers,
        float[] outputNormWeight,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQt,
        nint outputWeight, QuantizationType outputQt, int outputOutputDim, int outputInputDim,
        bool hostTokenEmbedding = false)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(cpuLayers);
        ArgumentNullException.ThrowIfNull(outputNormWeight);

        var layout = config.HybridLayout!;
        long totalBytes = 0;

        // Stage to the largest single matrix we will upload. Compute the bound
        // up-front so we only allocate one staging buffer (re-used across every
        // upload below — same pattern as VulkanNemotronHWeights).
        long stagingBytes = ComputeMaxStagingBytes(config, cpuLayers, outputNormWeight,
            outputOutputDim, outputInputDim, outputQt, tokenEmbedQt);
        VulkanWeightImportPolicy.Reset();
        using var staging = VulkanStagingBuffer.Create(device, stagingBytes);

        // Token embedding always dequantises to F32 — the embedding gather uses
        // vkCmdCopyBuffer byte offsets and needs a contiguous F32 layout.
        // hostTokenEmbedding (qwen4exp, #819): the caller gathers rows from the mmap'd table on the host, so only a one-row stub is uploaded -
        // the F32 table is 2.4 GiB at the released vocab, which on a box whose resident GPU memory is capped near the weights is the KV budget.
        var tokenEmbed = VulkanChunkedRowTable.Create(device, staging,
            tokenEmbedWeight, tokenEmbedQt, hostTokenEmbedding ? 1 : config.VocabSize, config.HiddenSize);
        totalBytes += tokenEmbed.TotalBytes;

        // #2082: narrow every GDN gate in one DirectStorage drain + one pair of command buffers before the layer loop (the per-gate path is the fallback).
        using var gateBatch = GdnGateBatch.Begin(device, cpuLayers.Select(l => l.Gdn).OfType<GdnTokenMixingWeights>());
        var layers = new LayerBuffers[config.NumLayers];
        for (int i = 0; i < config.NumLayers; i++)
        {
            var lw = cpuLayers[i];
            var attnNorm = UploadFloatArray(device, staging, lw.AttnNormWeight);
            var postAttnNorm = UploadFloatArray(device, staging, lw.PostAttnNormWeight);
            totalBytes += ((long)lw.AttnNormWeight.Length + lw.PostAttnNormWeight.Length) * sizeof(float);

            if (layout.LayerKind[i] == HybridLayerKind.GatedDeltaNet)
            {
                var gdn = UploadGdnLayer(device, staging, lw.Gdn!, out long gdnBytes);
                totalBytes += gdnBytes;
                layers[i] = new LayerBuffers(attnNorm, postAttnNorm, HybridLayerKind.GatedDeltaNet, gdn, null);
            }
            else
            {
                var attn = UploadFullAttnLayer(device, staging, lw.FullAttn!, out long attnBytes);
                totalBytes += attnBytes;
                layers[i] = new LayerBuffers(attnNorm, postAttnNorm, HybridLayerKind.Attention, null, attn);
            }
        }

        var outputNorm = UploadFloatArray(device, staging, outputNormWeight);
        totalBytes += (long)outputNormWeight.Length * sizeof(float);

        VulkanDevice.Buffer outputW;
        QuantizationType outputDeviceQt;
        long outputBytes;
        if (LmHeadBf16ToQ8 && outputQt == QuantizationType.BF16 && (outputInputDim % QuantFormat.LegacyGroupSize) == 0)
        {
            outputW = UploadBf16AsQ8_0(device, staging, outputWeight, outputOutputDim, outputInputDim, out outputBytes);
            outputDeviceQt = QuantizationType.Q8_0;
        }
        else
        {
            outputW = UploadProjectionMatrix(device, staging,
                outputWeight, outputQt, outputOutputDim, outputInputDim,
                forceF32: false, out outputDeviceQt, out outputBytes);
        }
        totalBytes += outputBytes;

        return new VulkanQwen3MoeHybridWeights(layers, tokenEmbed, outputNorm,
            outputW, outputDeviceQt, outputOutputDim, outputInputDim, totalBytes);
    }

    /// <summary>
    /// Uploads only the token embedding, final norm and LM head (no per-layer buffers). Used by architectures that borrow this class's
    /// recording machinery through a headless host and upload their own layers (LFM2-MoE, #1015).
    /// </summary>
    internal static VulkanQwen3MoeHybridWeights UploadHeadOnly(
        VulkanDevice device, ModelConfig config, float[] outputNormWeight,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQt,
        nint outputWeight, QuantizationType outputQt, int outputOutputDim, int outputInputDim)
    {
        long stagingBytes = Math.Max((long)config.VocabSize * config.HiddenSize * sizeof(float),
            ProjectionUploadBytes(outputOutputDim, outputInputDim, outputQt));
        stagingBytes = Math.Max(stagingBytes, (long)outputNormWeight.Length * sizeof(float));
        VulkanWeightImportPolicy.Reset();
        using var staging = VulkanStagingBuffer.Create(device, Math.Max(stagingBytes, 64));
        var tokenEmbed = VulkanChunkedRowTable.Create(device, staging,
            tokenEmbedWeight, tokenEmbedQt, config.VocabSize, config.HiddenSize);
        var outputNorm = UploadFloatArray(device, staging, outputNormWeight);
        var outputW = UploadProjectionMatrix(device, staging, outputWeight, outputQt, outputOutputDim, outputInputDim,
            forceF32: false, out var outputDeviceQt, out long outputBytes);
        long total = tokenEmbed.TotalBytes + (long)outputNormWeight.Length * sizeof(float) + outputBytes;
        return new VulkanQwen3MoeHybridWeights(Array.Empty<LayerBuffers>(), tokenEmbed, outputNorm,
            outputW, outputDeviceQt, outputOutputDim, outputInputDim, total);
    }

    /// <summary>#2082: GDN gate BF16 narrowing. Unset: a gate DirectStorage takes is narrowed on the device (no host copy), an aliased gate is kept, a staged gate is narrowed on the host; 1: force host narrowing; 0: off.</summary>
    internal static DotLLM.Models.Architectures.GdnGateNarrowing.Mode GdnGateNarrowMode { get; set; } =
        DotLLM.Models.Architectures.GdnGateNarrowing.ParseMode(Environment.GetEnvironmentVariable("DOTLLM_VK_GDN_GATE_BF16_NARROW"));

    /// <summary>
    /// Uploads a GDN alpha/beta gate projection. An F32 source whose every value is exactly representable in BF16 (the low 16 bits of each
    /// word are zero, as in Bonsai 2.5's F32-declared tensors that were BF16 in Bonsai 2) is uploaded as BF16: lossless per request, half the bytes. Default (#2082): narrowed only where the F32 gates would be staged anyway (the zero-copy import declined them); an aliased F32 gate is kept, so the default never costs device memory. DOTLLM_VK_GDN_GATE_BF16_NARROW=1 forces narrowing, =0 turns it off. Narrowing saves 45 MiB on Bonsai 2.5 when staged and costs 45 MiB when it replaces an alias. The ForwardBatchFused_SameGemmRoute mismatch that held this back was the BF16 multi-column GEMV ignoring SmallRowGemvEnabled, not the narrowing. The narrowed copy is a staged upload, so the F32 source pages are dead afterwards and are noted for the #438 release.
    /// Anything else goes through <see cref="UploadProjectionMatrix"/> unchanged.
    /// </summary>
    internal static unsafe VulkanDevice.Buffer UploadGdnGateProjection(
        VulkanDevice device, VulkanStagingBuffer staging, nint src, QuantizationType qt, int outputDim, int inputDim, bool allowNarrow,
        out QuantizationType deviceQt, out long uploadedBytes)
    {
        var mode = allowNarrow ? GdnGateNarrowMode : DotLLM.Models.Architectures.GdnGateNarrowing.Mode.Off;
        var uploader = new GateUploader(device, staging, src, qt, outputDim, inputDim);
        var buf = DotLLM.Models.Architectures.GdnGateNarrowing.Upload(mode, qt == QuantizationType.F32, (inputDim & 1) == 0, uploader, out var kind);
        LastGateUploadKind = kind;
        deviceQt = uploader.DeviceQt;
        uploadedBytes = uploader.UploadedBytes;
        return buf;
    }

    /// <summary>
    /// Narrows every GDN gate of a model in one pass before the layer loop (#2082): all the gates are read by DirectStorage into ONE transient heap with a single
    /// drain, narrowed by one command buffer with a flag word per gate, and the results are handed to <see cref="UploadGdnGateProjection"/> as it reaches each
    /// gate. Without the batch every gate pays its own queue drain behind the persistent reads (+14 % on a 2.9 s Bonsai 2.5 load, +21 % with a shared queue).
    /// Null (per-gate path) when the policy is not Auto, DirectStorage or the kernel is unavailable, or any gate is not eligible.
    /// </summary>
    internal sealed class GdnGateBatch : IDisposable
    {
        [ThreadStatic] private static GdnGateBatch? s_current;

        internal static GdnGateBatch? Current => s_current;

        private readonly VulkanDevice _device;
        private readonly Dictionary<nint, (VulkanDevice.Buffer? Narrowed, bool Inexact)> _results = new();

        private GdnGateBatch(VulkanDevice device) { _device = device; }

        internal static GdnGateBatch? Begin(VulkanDevice device, IEnumerable<GdnTokenMixingWeights> layers)
        {
            if (GdnGateNarrowMode != DotLLM.Models.Architectures.GdnGateNarrowing.Mode.Auto) return null;
            var items = new List<(nint Src, long Bytes)>();
            var counts = new List<long>();
            foreach (var g in layers)
            {
                foreach (var (w, qt, o, i) in new[] { (g.AlphaWeight, g.AlphaQuantType, g.AlphaOutputDim, g.AlphaInputDim), (g.BetaWeight, g.BetaQuantType, g.BetaOutputDim, g.BetaInputDim) })
                {
                    if (qt != QuantizationType.F32 || (i & 1) != 0) continue;
                    if (!Kernels.GdnGateNarrowF32Kernel.Fits((long)o * i)) return null;   // checked before anything is loaded
                    items.Add((w, (long)o * i * sizeof(float)));
                    counts.Add((long)o * i);
                }
            }
            if (items.Count == 0 || items.Count > Kernels.KernelSupport.DefaultMaxSetsPerPool) return null;
            var kernel = Kernels.GdnGateNarrowF32Kernel.For(device);
            if (kernel is null || !VulkanWeightImportPolicy.TryDirectTransientBatch(device, items, out var transients))
                return null;
            var batch = new GdnGateBatch(device);
            try
            {
                var results = new Kernels.GdnGateNarrowF32Kernel.NarrowResult[items.Count];
                var narrowed = new VulkanDevice.Buffer?[items.Count];
                kernel.TryNarrowBatch(transients, counts,
                    bytes => VulkanWeightImportPolicy.TryAllocateInDirectSlab(device, bytes) ?? device.AllocateDeviceLocal(bytes),
                    results, narrowed);
                for (int k = 0; k < items.Count; k++)
                {
                    if (results[k] == Kernels.GdnGateNarrowF32Kernel.NarrowResult.Unsupported) continue;   // per-gate path decides
                    batch._results[items[k].Src] = (narrowed[k], results[k] == Kernels.GdnGateNarrowF32Kernel.NarrowResult.Inexact);
                }
            }
            catch
            {
                batch.Dispose();
                throw;
            }
            finally { VulkanWeightImportPolicy.ReleaseDirectTransientBatch(device, transients); }
            s_current = batch;
            return batch;
        }

        /// <summary>Hands out the prefetched verdict of the gate at <paramref name="src"/>; false when it was not part of the batch.</summary>
        internal bool TryTake(nint src, out VulkanDevice.Buffer? narrowed, out bool inexact)
        {
            narrowed = null;
            inexact = false;
            if (!_results.Remove(src, out var r)) return false;
            narrowed = r.Narrowed;
            inexact = r.Inexact;
            return true;
        }

        public void Dispose()
        {
            if (ReferenceEquals(s_current, this)) s_current = null;
            foreach (var r in _results.Values) r.Narrowed?.Dispose();
            _results.Clear();
        }
    }

    /// <summary>Test hook: what the last <see cref="UploadGdnGateProjection"/> did.</summary>
    internal static DotLLM.Models.Architectures.GdnGateNarrowing.UploadKind LastGateUploadKind { get; private set; }

    /// <summary>The Vulkan side of <see cref="DotLLM.Models.Architectures.GdnGateNarrowing.Upload{TBuf}"/>.</summary>
    private sealed unsafe class GateUploader(VulkanDevice device, VulkanStagingBuffer staging, nint src, QuantizationType qt, int outputDim, int inputDim)
        : DotLLM.Models.Architectures.GdnGateNarrowing.IGateUploader<VulkanDevice.Buffer>
    {
        private readonly long _count = (long)outputDim * inputDim;

        public QuantizationType DeviceQt { get; private set; } = QuantizationType.F32;

        public long UploadedBytes { get; private set; }

        public DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult TryDirectNarrow(out VulkanDevice.Buffer? narrowed)
        {
            narrowed = null;
            if (GdnGateBatch.Current is { } batch && batch.TryTake(src, out var pre, out bool preInexact))
            {
                if (preInexact)
                {
                    VulkanWeightImportPolicy.NoteDirectNarrowInexact();
                    return DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult.Inexact;
                }
                narrowed = pre;
                VulkanWeightImportPolicy.NoteDirectNarrowed(_count * sizeof(float));
                DeviceQt = QuantizationType.BF16;
                UploadedBytes = _count * 2;
                return DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult.Narrowed;
            }
            var kernel = Kernels.GdnGateNarrowF32Kernel.For(device);
            // The dispatch limit is checked BEFORE anything is loaded: an unsupported size must not cost a transient read.
            if (kernel is null || !Kernels.GdnGateNarrowF32Kernel.Fits(_count) || !VulkanWeightImportPolicy.TryDirectTransient(device, src, _count * sizeof(float), out var transient))
                return DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult.Declined;
            var results = new Kernels.GdnGateNarrowF32Kernel.NarrowResult[1];
            var outBufs = new VulkanDevice.Buffer?[1];
            try
            {
                // Two passes inside: a verdict first, and the BF16 destination (room in the DirectStorage slabs where the F32 original would have lived)
                // is allocated only if the gate is exact, so a rejected gate leaves nothing behind.
                kernel.TryNarrowBatch([transient!], [_count],
                    bytes => VulkanWeightImportPolicy.TryAllocateInDirectSlab(device, bytes) ?? device.AllocateDeviceLocal(bytes), results, outBufs);
            }
            finally { VulkanWeightImportPolicy.ReleaseDirectTransient(device, transient!); }
            narrowed = outBufs[0];
            if (results[0] == Kernels.GdnGateNarrowF32Kernel.NarrowResult.Unsupported)
                return DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult.Declined;
            if (DotLLM.Models.Architectures.GdnGateNarrowing.FromKernelVerdict(narrowed is not null) == DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult.Inexact)
            {
                VulkanWeightImportPolicy.NoteDirectNarrowInexact();
                return DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult.Inexact;
            }
            VulkanWeightImportPolicy.NoteDirectNarrowed(_count * sizeof(float));
            DeviceQt = QuantizationType.BF16;
            UploadedBytes = _count * 2;
            return DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult.Narrowed;
        }

        public bool TryDirectF32(out VulkanDevice.Buffer? kept)
        {
            if (VulkanWeightImportPolicy.TryDirectPersistent(device, src, _count * sizeof(float), out kept))
            {
                DeviceQt = QuantizationType.F32;
                UploadedBytes = _count * sizeof(float);
                return true;
            }
            return false;
        }

        public bool TryHostAlias(out VulkanDevice.Buffer? alias)
        {
            // DirectStorage was already offered by TryDirectNarrow (a transient load never counts as a decline); only the host alias is left.
            if (VulkanWeightImportPolicy.TryImport(device, src, _count * sizeof(float), out alias, allowDirect: false))
            {
                DeviceQt = QuantizationType.F32;
                UploadedBytes = _count * sizeof(float);
                return true;
            }
            return false;
        }

        public bool IsExactlyBf16() => DotLLM.Models.Architectures.GdnGateNarrowing.IsExactlyBf16(src, _count);

        public VulkanDevice.Buffer HostNarrow()
        {
            // Aligned native scratch (never a managed array); freed on return, UploadBytes copies into the staging slot first.
            nint tmp = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(_count * 2), 64);
            try
            {
                DotLLM.Models.Architectures.GdnGateNarrowing.NarrowToBf16(src, (ushort*)tmp, _count);
                UploadedBytes = _count * 2;
                var buf = device.AllocateDeviceLocal(UploadedBytes);
                staging.UploadBytes(tmp, UploadedBytes, buf);
                // The F32 source is dead after this copy: count it as staged so the #438 ledger and the source-page release see it.
                VulkanWeightImportPolicy.NoteStaged(src, _count * sizeof(float), "gdn_gate_bf16_narrowed");
                DeviceQt = QuantizationType.BF16;
                return buf;
            }
            finally { System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)tmp); }
        }

        public VulkanDevice.Buffer KeepF32(bool importTried)
        {
            var buf = UploadProjectionMatrix(device, staging, src, qt, outputDim, inputDim, forceF32: false, out var deviceQt, out long bytes, importTried);
            DeviceQt = deviceQt;
            UploadedBytes = bytes;
            return buf;
        }
    }

    internal static GdnLayerBuffers UploadGdnLayer(
        VulkanDevice device, VulkanStagingBuffer staging,
        GdnTokenMixingWeights gdnW, out long uploadedBytes)
    {
        uploadedBytes = 0;
        var qkv = UploadProjectionMatrix(device, staging, gdnW.QkvWeight, gdnW.QkvQuantType,
            gdnW.QkvOutputDim, gdnW.QkvInputDim, forceF32: false, out var qkvQt, out long qkvBytes);
        var gate = UploadProjectionMatrix(device, staging, gdnW.GateWeight, gdnW.GateQuantType,
            gdnW.GateOutputDim, gdnW.GateInputDim, forceF32: false, out var gateQt, out long gateBytes);
        // Bonsai 2.5 declares ssm_alpha/ssm_beta F32 where Bonsai 2 declared BF16; every value is exactly BF16-representable (checked at upload),
        // so the device copy is narrowed to BF16 where it would be staged anyway (half the bytes, the kernels Bonsai 2 used; DOTLLM_VK_GDN_GATE_BF16_NARROW=1 forces, =0 opts out): see UploadGdnGateProjection (#2072, #2082).
        var alpha = UploadGdnGateProjection(device, staging, gdnW.AlphaWeight, gdnW.AlphaQuantType,
            gdnW.AlphaOutputDim, gdnW.AlphaInputDim, allowNarrow: true, out var alphaQt, out long alphaBytes);
        var beta = UploadGdnGateProjection(device, staging, gdnW.BetaWeight, gdnW.BetaQuantType,
            gdnW.BetaOutputDim, gdnW.BetaInputDim, allowNarrow: true, out var betaQt, out long betaBytes);
        var conv1dWeight = UploadFloatArray(device, staging, gdnW.Conv1dWeight);
        var conv1dBias = UploadFloatArray(device, staging, gdnW.Conv1dBias);
        var ssmNorm = UploadFloatArray(device, staging, gdnW.SsmNormWeight);
        var outBuf = UploadProjectionMatrix(device, staging, gdnW.OutWeight, gdnW.OutQuantType,
            gdnW.OutOutputDim, gdnW.OutInputDim, forceF32: false, out var outQt, out long outBytes);

        // A and dt_bias feed the gdn_decay_f32 shader — tiny (nVHead floats
        // each, 64 bytes at qwen35moe) but uploaded once at load so the GDN
        // forward never needs to push them per call.
        var aDevice = UploadFloatArray(device, staging, gdnW.A);
        var dtBiasDevice = UploadFloatArray(device, staging, gdnW.DtBias);

        uploadedBytes = qkvBytes + gateBytes + alphaBytes + betaBytes + outBytes
            + (long)gdnW.Conv1dWeight.Length * sizeof(float)
            + (long)gdnW.Conv1dBias.Length * sizeof(float)
            + (long)gdnW.SsmNormWeight.Length * sizeof(float)
            + (long)gdnW.A.Length * sizeof(float)
            + (long)gdnW.DtBias.Length * sizeof(float);

        return new GdnLayerBuffers(
            qkv, qkvQt, gdnW.QkvInputDim, gdnW.QkvOutputDim,
            gate, gateQt, gdnW.GateInputDim, gdnW.GateOutputDim,
            alpha, alphaQt, gdnW.AlphaInputDim, gdnW.AlphaOutputDim,
            beta, betaQt, gdnW.BetaInputDim, gdnW.BetaOutputDim,
            conv1dWeight, conv1dBias,
            ssmNorm,
            outBuf, outQt, gdnW.OutInputDim, gdnW.OutOutputDim,
            aDevice: aDevice,
            dtBiasDevice: dtBiasDevice,
            aHost: gdnW.A,
            dtBiasHost: gdnW.DtBias);
    }

    internal static FullAttnLayerBuffers UploadFullAttnLayer(
        VulkanDevice device, VulkanStagingBuffer staging,
        Qwen3FullAttnWeights attnW, out long uploadedBytes)
    {
        var q = UploadProjectionMatrix(device, staging, attnW.QWeight, attnW.QQuantType,
            attnW.QOutputDim, attnW.QInputDim, forceF32: false, out var qQt, out long qBytes);
        var k = UploadProjectionMatrix(device, staging, attnW.KWeight, attnW.KQuantType,
            attnW.KOutputDim, attnW.KInputDim, forceF32: false, out var kQt, out long kBytes);
        var v = UploadProjectionMatrix(device, staging, attnW.VWeight, attnW.VQuantType,
            attnW.VOutputDim, attnW.VInputDim, forceF32: false, out var vQt, out long vBytes);
        var o = UploadProjectionMatrix(device, staging, attnW.OWeight, attnW.OQuantType,
            attnW.OOutputDim, attnW.OInputDim, forceF32: false, out var oQt, out long oBytes);
        var qNorm = UploadFloatArray(device, staging, attnW.QNormWeight);
        var kNorm = UploadFloatArray(device, staging, attnW.KNormWeight);
        uploadedBytes = qBytes + kBytes + vBytes + oBytes
            + (long)(attnW.QNormWeight.Length + attnW.KNormWeight.Length) * sizeof(float);

        return new FullAttnLayerBuffers(
            q, qQt, attnW.QInputDim, attnW.QOutputDim,
            k, kQt, attnW.KInputDim, attnW.KOutputDim,
            v, vQt, attnW.VInputDim, attnW.VOutputDim,
            o, oQt, attnW.OInputDim, attnW.OOutputDim,
            qNorm, kNorm,
            attnW.NumKvHeads);
    }

    // ── Quant-on-device policy ──────────────────────────────────────────────
    // Same matrix as VulkanNemotronHWeights — keep raw blocks on device when
    // the contraction axis is aligned to the format's group size; otherwise
    // dequantise to F32 at upload.

    private static bool KeepQ8(QuantizationType qt, int k) => qt == QuantizationType.Q8_0 && (k % 32) == 0;
    private static bool KeepQ4K(QuantizationType qt, int k) => qt == QuantizationType.Q4_K && (k % 256) == 0;
    private static bool KeepQ5K(QuantizationType qt, int k) => qt == QuantizationType.Q5_K && (k % 256) == 0;
    private static bool KeepQ6K(QuantizationType qt, int k) => qt == QuantizationType.Q6_K && (k % 256) == 0;
    // Q2_K / Q3_K / IQ4_XS / IQ1_S / IQ4_NL: the hybrid-dense and MoE-hybrid RecordMatmul dispatch tables have GEMV + GEMM cases for
    // all of these, but without an entry here the weights were silently widened to F32 at load (IQ4_XS Tev1-4B decoded at 6 tok/s
    // streaming 17 GB per token instead of ~2.2 GB packed, and needed ~7x the device memory). Issue #627.
    private static bool KeepQ2K(QuantizationType qt, int k) => qt == QuantizationType.Q2_K && (k % 256) == 0;
    private static bool KeepQ3K(QuantizationType qt, int k) => qt == QuantizationType.Q3_K && (k % 256) == 0;
    private static bool KeepIq4Xs(QuantizationType qt, int k) => qt == QuantizationType.IQ4_XS && (k % 256) == 0;
    private static bool KeepIq1S(QuantizationType qt, int k) => qt == QuantizationType.IQ1_S && (k % 256) == 0;
    private static bool KeepIq4Nl(QuantizationType qt, int k) => qt == QuantizationType.IQ4_NL && (k % 32) == 0;
    private static bool KeepIq2Xxs(QuantizationType qt, int k) => qt == QuantizationType.IQ2_XXS && (k % 256) == 0;
    private static bool KeepIq2Xs(QuantizationType qt, int k) => qt == QuantizationType.IQ2_XS && (k % 256) == 0;
    private static bool KeepIq2S(QuantizationType qt, int k) => qt == QuantizationType.IQ2_S && (k % 256) == 0;
    private static bool KeepIq3Xxs(QuantizationType qt, int k) => qt == QuantizationType.IQ3_XXS && (k % 256) == 0;
    private static bool KeepIq3S(QuantizationType qt, int k) => qt == QuantizationType.IQ3_S && (k % 256) == 0;
    private static bool KeepF16(QuantizationType qt, int k) => qt == QuantizationType.F16 && (k & 1) == 0;
    private static bool KeepBf16(QuantizationType qt, int k) => qt == QuantizationType.BF16 && (k & 1) == 0;

    // Legacy 32-element-block quants (#921 / #1140 / KERNEL_INSIGHTS_REUSE M1): the dense loader (VulkanWeights.DeviceQuantTypeFor) has kept
    // Q5_0 since #568, Q4_0 since #1018, Q4_1 since #1171 and Q5_1 since #1600, but this table never grew the arms, so a hybrid file with a
    // legacy-quant projection (Q5_1 shared-expert downs, Q4_0 ollama-style files, Q5_0/Q4_1 outputs) was widened to F32 at load - 4x the
    // bytes of Q8_0-class storage, 5.3-7x of a 4/5-bit block, on every such tensor. Rule 2 (CLAUDE.md): quantized weights run quantized.
    // Both hybrid hosts' RecordMatmul tables carry a dispatch arm for each of these four (VulkanQwen3MoeHybridTransformerModel and
    // VulkanQwen3HybridDenseTransformerModel; VulkanHybridKeepPackedDispatchTests pins the pairing), on the kernels the dense host already
    // runs: Q5_0 F32-in GEMV / tiled GEMM / coopmat GEMM, Q5_1 F32-in GEMV / tiled GEMM, Q4_0 and Q4_1 F32-in GEMV / dp4a MMVQ / coopmat
    // GEMM / tiled GEMM. Q4_0 honours the same DOTLLM_VK_Q4_0_NATIVE=0 opt-out as the dense loader.
    private static bool KeepQ5_0(QuantizationType qt, int k, bool legacy) => legacy && qt == QuantizationType.Q5_0 && (k % 32) == 0;
    private static bool KeepQ5_1(QuantizationType qt, int k, bool legacy) => legacy && qt == QuantizationType.Q5_1 && (k % 32) == 0;
    private static bool KeepQ4_0(QuantizationType qt, int k, bool legacy) => legacy && qt == QuantizationType.Q4_0 && (k % 32) == 0 && VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled;
    private static bool KeepQ4_1(QuantizationType qt, int k, bool legacy) => legacy && qt == QuantizationType.Q4_1 && (k % 32) == 0;

    /// <summary>A/B switch for #921: <c>DOTLLM_VK_HYBRID_LEGACY_PACKED=0</c> restores the pre-#921 widening of Q4_0 / Q4_1 / Q5_0 / Q5_1
    /// hybrid projections to F32 (resident-bytes and greedy-identity comparisons). Read once at startup; tests may set it.</summary>
    internal static bool LegacyPackedEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_HYBRID_LEGACY_PACKED") != "0";

    // PQ2_0 (PrismML Bonsai ternary) packs 128 weights per group into 34 bytes: an f16 group
    // scale plus 2.125 bits per weight. Widening it to F32 is a ~15x expansion — for Bonsai 2 27B
    // that is ~108 GB of device-local memory against a 93 GiB budget, which is how the load used
    // to die with VK_ERROR_OUT_OF_DEVICE_MEMORY on a heap that looked empty
    // (.docs/BONSAI2_27B_SUPPORT.md). Keeping it packed is not an optimisation here, it is the
    // difference between loading and not loading.
    // Upstream ggml Q2_0 (#2074: Ternary-Bonsai-2.5 Q2_0 file): 18 bytes per 64 weights, codes -1/0/+1/+2 times an fp16 block scale. Same argument as
    // PQ2_0: 2.25 bpw packed against 32 widened, so keeping it packed is the difference between loading and not. K % 64 == 0.
    private static bool KeepQ2_0(QuantizationType qt, int k) => qt == QuantizationType.Q2_0 && (k % 64) == 0;

    private static bool KeepPQ2_0(QuantizationType qt, int k) => qt == QuantizationType.PQ2_0 && (k % 128) == 0;

    // PTQ1_0 packs the same 128 weights into 28 bytes (1.75 bpw) — the same argument as PQ2_0
    // above, only more so. Added together with its dispatch arms in
    // VulkanQwen3HybridDenseTransformerModel.RecordMatmul and
    // VulkanQwen3MoeHybridTransformerModel.RecordMatmul (#436): this class is shared by BOTH
    // hybrid models, so a keep-packed arm here without a dispatch arm in each of them is not a
    // missing optimisation, it is an inference-time throw for whichever model was not the one
    // being tested. That is exactly how PQ2_0 broke.
    private static bool KeepPTQ1_0(QuantizationType qt, int k) => qt == QuantizationType.PTQ1_0 && (k % 128) == 0;

    private static bool KeepNative(QuantizationType qt, int k, bool? legacyPacked = null)
        => KeepQ8(qt, k) || KeepQ4K(qt, k) || KeepQ5K(qt, k) || KeepQ6K(qt, k)
        || KeepQ2K(qt, k) || KeepQ3K(qt, k) || KeepIq4Xs(qt, k) || KeepIq1S(qt, k) || KeepIq4Nl(qt, k)
        || KeepIq2Xxs(qt, k) || KeepIq2Xs(qt, k) || KeepIq2S(qt, k)
        || KeepIq3Xxs(qt, k) || KeepIq3S(qt, k)
        || KeepQ5_0(qt, k, legacyPacked ?? LegacyPackedEnabled) || KeepQ5_1(qt, k, legacyPacked ?? LegacyPackedEnabled)
        || KeepQ4_0(qt, k, legacyPacked ?? LegacyPackedEnabled) || KeepQ4_1(qt, k, legacyPacked ?? LegacyPackedEnabled)
        || KeepF16(qt, k) || KeepBf16(qt, k) || KeepPQ2_0(qt, k) || KeepPTQ1_0(qt, k) || KeepQ2_0(qt, k);

    /// <summary>
    /// The on-device storage type this loader gives a <paramref name="qt"/> projection whose contraction axis is <paramref name="k"/>:
    /// the source type when it is kept packed, <see cref="QuantizationType.F32"/> when it is widened at upload. Internal for the
    /// loader/dispatch pairing test (every kept type must have a <c>RecordMatmul</c> arm in BOTH hybrid hosts).
    /// </summary>
    internal static QuantizationType DeviceQuantTypeForProjection(QuantizationType qt, int k) => DeviceQuantTypeFor(qt, k);

    private static QuantizationType DeviceQuantTypeFor(QuantizationType qt, int k, bool? legacyPacked = null)
    {
        bool legacy = legacyPacked ?? LegacyPackedEnabled;
        if (KeepQ8(qt, k)) return QuantizationType.Q8_0;
        if (KeepQ5_0(qt, k, legacy)) return QuantizationType.Q5_0;
        if (KeepQ5_1(qt, k, legacy)) return QuantizationType.Q5_1;
        if (KeepQ4_0(qt, k, legacy)) return QuantizationType.Q4_0;
        if (KeepQ4_1(qt, k, legacy)) return QuantizationType.Q4_1;
        if (KeepQ4K(qt, k)) return QuantizationType.Q4_K;
        if (KeepQ5K(qt, k)) return QuantizationType.Q5_K;
        if (KeepQ6K(qt, k)) return QuantizationType.Q6_K;
        if (KeepQ2K(qt, k)) return QuantizationType.Q2_K;
        if (KeepQ3K(qt, k)) return QuantizationType.Q3_K;
        if (KeepIq4Xs(qt, k)) return QuantizationType.IQ4_XS;
        if (KeepIq1S(qt, k)) return QuantizationType.IQ1_S;
        if (KeepIq4Nl(qt, k)) return QuantizationType.IQ4_NL;
        if (KeepIq2Xxs(qt, k)) return QuantizationType.IQ2_XXS;
        if (KeepIq2Xs(qt, k)) return QuantizationType.IQ2_XS;
        if (KeepIq2S(qt, k)) return QuantizationType.IQ2_S;
        if (KeepIq3Xxs(qt, k)) return QuantizationType.IQ3_XXS;
        if (KeepIq3S(qt, k)) return QuantizationType.IQ3_S;
        if (KeepF16(qt, k)) return QuantizationType.F16;
        if (KeepBf16(qt, k)) return QuantizationType.BF16;
        if (KeepPQ2_0(qt, k)) return QuantizationType.PQ2_0;
        if (KeepPTQ1_0(qt, k)) return QuantizationType.PTQ1_0;
        if (KeepQ2_0(qt, k)) return QuantizationType.Q2_0;
        return QuantizationType.F32;
    }

    internal static long ProjectionUploadBytes(int outputDim, int inputDim, QuantizationType qt)
        => ProjectionUploadBytes(outputDim, inputDim, qt, legacyPacked: null);

    /// <summary>As <see cref="ProjectionUploadBytes(int, int, QuantizationType)"/> with the #921 legacy keep-packed switch forced
    /// (tests: the pre-#921 widened size without touching the process-wide <see cref="LegacyPackedEnabled"/>).</summary>
    internal static long ProjectionUploadBytes(int outputDim, int inputDim, QuantizationType qt, bool? legacyPacked)
    {
        if (KeepNative(qt, inputDim, legacyPacked))
        {
            QuantizationType keep = DeviceQuantTypeFor(qt, inputDim, legacyPacked);
            return Dequantize.RowByteSize(inputDim, keep) * outputDim;
        }
        return (long)outputDim * inputDim * sizeof(float);
    }

    private static long ComputeMaxStagingBytes(
        ModelConfig config, Qwen3MoeLayerWeights[] cpuLayers, float[] outputNormWeight,
        int outputOutputDim, int outputInputDim, QuantizationType outputQt, QuantizationType tokenEmbedQt)
    {
        long max = (long)config.VocabSize * config.HiddenSize * sizeof(float);
        max = Math.Max(max, ProjectionUploadBytes(outputOutputDim, outputInputDim, outputQt));
        max = Math.Max(max, (long)outputNormWeight.Length * sizeof(float));

        for (int i = 0; i < cpuLayers.Length; i++)
        {
            var lw = cpuLayers[i];
            max = Math.Max(max, (long)lw.AttnNormWeight.Length * sizeof(float));
            max = Math.Max(max, (long)lw.PostAttnNormWeight.Length * sizeof(float));

            if (lw.Gdn is { } g)
            {
                max = Math.Max(max, ProjectionUploadBytes(g.QkvOutputDim, g.QkvInputDim, g.QkvQuantType));
                max = Math.Max(max, ProjectionUploadBytes(g.GateOutputDim, g.GateInputDim, g.GateQuantType));
                max = Math.Max(max, ProjectionUploadBytes(g.AlphaOutputDim, g.AlphaInputDim, g.AlphaQuantType));
                max = Math.Max(max, ProjectionUploadBytes(g.BetaOutputDim, g.BetaInputDim, g.BetaQuantType));
                max = Math.Max(max, ProjectionUploadBytes(g.OutOutputDim, g.OutInputDim, g.OutQuantType));
                max = Math.Max(max, (long)g.Conv1dWeight.Length * sizeof(float));
                max = Math.Max(max, (long)g.Conv1dBias.Length * sizeof(float));
                max = Math.Max(max, (long)g.SsmNormWeight.Length * sizeof(float));
                max = Math.Max(max, (long)g.A.Length * sizeof(float));
                max = Math.Max(max, (long)g.DtBias.Length * sizeof(float));
            }
            if (lw.FullAttn is { } a)
            {
                max = Math.Max(max, ProjectionUploadBytes(a.QOutputDim, a.QInputDim, a.QQuantType));
                max = Math.Max(max, ProjectionUploadBytes(a.KOutputDim, a.KInputDim, a.KQuantType));
                max = Math.Max(max, ProjectionUploadBytes(a.VOutputDim, a.VInputDim, a.VQuantType));
                max = Math.Max(max, ProjectionUploadBytes(a.OOutputDim, a.OInputDim, a.OQuantType));
                max = Math.Max(max, (long)a.QNormWeight.Length * sizeof(float));
                max = Math.Max(max, (long)a.KNormWeight.Length * sizeof(float));
            }
        }
        return Math.Max(max, 64);
    }

    /// <summary>
    /// #1816: a BF16 LM head is requantized to Q8_0 at load, ON by default (James, #1829; <c>DOTLLM_VK_LMHEAD_BF16_TO_Q8=0</c> keeps exact BF16). The head is the
    /// largest per-token read of a decode (Clover-35B-A3B: [248320 x 2048] BF16 = 1.02 GB, 5.0 ms/token at ~200 GB/s; Q8_0 is 0.54 GB).
    /// A narrower re-encoding, not an expansion; the logits change by Q8_0's rounding (mean KL 5-8e-5 vs BF16, top-1 99.7-99.8%).
    /// </summary>
    internal static bool LmHeadBf16ToQ8 { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_LMHEAD_BF16_TO_Q8") != "0";

    /// <summary>
    /// Requantizes a row-major BF16 matrix to Q8_0 (ggml <c>quantize_row_q8_0</c>) straight into the mapped staging chunks and uploads it.
    /// Bounded: host memory is the existing staging buffer plus one <paramref name="inputDim"/>-float row per worker; the BF16 source is
    /// read from the mmap. Logged with source / device bytes and wall time.
    /// </summary>
    internal static unsafe VulkanDevice.Buffer UploadBf16AsQ8_0(
        VulkanDevice device, VulkanStagingBuffer staging, nint srcPtr, int outputDim, int inputDim, out long uploadedBytes)
    {
        long rowBytes = (long)(inputDim / QuantFormat.LegacyGroupSize) * QuantFormat.Q8_0BlockBytes;
        uploadedBytes = rowBytes * outputDim;
        var buf = device.AllocateDeviceLocal(uploadedBytes);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        staging.UploadRows(outputDim, rowBytes, buf, 0, (chunkPtr, firstRow, rowCount) =>
        {
            Parallel.For(0, rowCount, () => new float[inputDim], (r, _, row) =>
            {
                ushort* src = (ushort*)srcPtr + ((long)firstRow + r) * inputDim;   // long: vocab x dim can exceed 2^31
                for (int i = 0; i < inputDim; i++) row[i] = BitConverter.Int32BitsToSingle(src[i] << 16);
                Quantize.FromFloat32(row, inputDim, QuantizationType.Q8_0, new Span<byte>((byte*)chunkPtr + r * rowBytes, checked((int)rowBytes)));
                return row;
            }, _ => { });
        });
        long srcBytes = (long)outputDim * inputDim * 2;
        Console.Error.WriteLine(
            $"[dotLLM] Vulkan LM head BF16 -> Q8_0 at load (default; DOTLLM_VK_LMHEAD_BF16_TO_Q8=0 keeps BF16, #1816): [{outputDim} x {inputDim}] " +
            $"{srcBytes / 1048576.0:F0} MiB -> {uploadedBytes / 1048576.0:F0} MiB in {sw.Elapsed.TotalMilliseconds:F0} ms " +
            $"(staging chunks of {staging.Capacity / 1048576.0:F0} MiB, one {inputDim}-float row per worker; no other host copy)");
        return buf;
    }

    /// <summary>
    /// Uploads one projection matrix from an unmanaged source pointer. Keeps
    /// the source quant bytes verbatim on device when the contraction axis
    /// alignment permits, otherwise dequantises to F32 on the host before
    /// upload.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Zero-copy fast path (issue #508).</b> This helper is the upload path for
    /// <i>four</i> models — Bonsai 2 27B and the Qwen3 hybrid dense stack via
    /// <c>VulkanQwen3HybridDenseWeights</c>, Qwen3-MoE-hybrid here, and (through its own
    /// copy of the same shape) Nemotron-H — and until #508 every one of them staged
    /// unconditionally, leaving the bytes resident twice on a UMA APU. When the device
    /// image is the source bytes verbatim, <see cref="VulkanWeightImportPolicy"/> aliases
    /// the mmap'd pages instead; the staging copy below is the fallback. The widening
    /// branches cannot import — their device image is a host dequant of the source, not
    /// the source — so they stage and register the dead source range for #438.
    /// </para>
    /// </remarks>
    internal static unsafe VulkanDevice.Buffer UploadProjectionMatrix(
        VulkanDevice device, VulkanStagingBuffer staging,
        nint srcPtr, QuantizationType qt, int outputDim, int inputDim,
        bool forceF32,
        out QuantizationType deviceQuantType,
        out long uploadedBytes,
        bool importTried = false)
    {
        long elems = (long)outputDim * inputDim;
        long sourceBytes = Dequantize.RowByteSize(inputDim, qt) * outputDim;

        if (!forceF32 && KeepNative(qt, inputDim))
        {
            QuantizationType keepQt = DeviceQuantTypeFor(qt, inputDim);
            long rowBytes = Dequantize.RowByteSize(inputDim, keepQt);
            long bytes = rowBytes * outputDim;

            deviceQuantType = keepQt;
            uploadedBytes = bytes;

            if (VulkanWeightImportPolicy.TryImport(device, srcPtr, bytes, out var imported))
                return imported!;

            var buf = device.AllocateDeviceLocal(bytes);
            staging.UploadBytes(srcPtr, bytes, buf);
            VulkanWeightImportPolicy.NoteStaged(srcPtr, bytes);
            return buf;
        }

        deviceQuantType = QuantizationType.F32;
        uploadedBytes = elems * sizeof(float);

        // An F32 source reaches the device byte-for-byte even on the "widening" arm —
        // there is nothing to widen — so it is an import candidate too (#508).
        if (qt == QuantizationType.F32 && !importTried   // importTried: the caller already offered it to every import tier (#2082)
            && VulkanWeightImportPolicy.TryImport(device, srcPtr, uploadedBytes, out var importedF32))
            return importedF32!;

        VulkanWeightImportPolicy.NoteStaged(
            srcPtr, sourceBytes,
            qt == QuantizationType.F32 ? null : "not_source_bytes");

        long fpBytes = elems * sizeof(float);
        var fpBuf = device.AllocateDeviceLocal(fpBytes);

        if (qt == QuantizationType.F32)
        {
            staging.UploadBytes(srcPtr, fpBytes, fpBuf);
        }
        else if (qt == QuantizationType.F16)
        {
            staging.UploadRows(outputDim, (long)inputDim * sizeof(float), fpBuf, 0,
                (chunkPtr, firstRow, rowCount) =>
                {
                    long elemOff = firstRow * inputDim;
                    long n = (long)rowCount * inputDim;
                    System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(
                        new ReadOnlySpan<Half>((void*)(srcPtr + (nint)(elemOff * 2)), checked((int)n)),
                        new Span<float>((void*)chunkPtr, checked((int)n)));
                });
        }
        else
        {
            long rowBytes = Dequantize.RowByteSize(inputDim, qt);
            staging.UploadRows(outputDim, (long)inputDim * sizeof(float), fpBuf, 0,
                (chunkPtr, firstRow, rowCount) =>
                {
                    float* dst = (float*)chunkPtr;
                    for (int i = 0; i < rowCount; i++)
                    {
                        nint rowSrc = srcPtr + (nint)((firstRow + i) * rowBytes);
                        Dequantize.ToFloat32(rowSrc, inputDim, qt,
                            new Span<float>(dst + (long)i * inputDim, inputDim));
                    }
                });
        }

        deviceQuantType = QuantizationType.F32;
        uploadedBytes = fpBytes;
        return fpBuf;
    }

    /// <summary>
    /// Uploads a quantised projection verbatim (no widening, no <see cref="KeepNative"/> gate): the zero-copy mmap import when
    /// <see cref="VulkanWeightImportPolicy"/> allows it, a staged copy otherwise. For a type whose kernels the CALLER has verified exist
    /// (native Q4_0 on LFM2.5, #1018); the shared <see cref="UploadProjectionMatrix"/> deliberately does not keep Q4_0 so the other hybrid
    /// models, whose dispatch tables have no Q4_0 arm, keep their old behaviour.
    /// </summary>
    internal static VulkanDevice.Buffer UploadRawQuantMatrix(
        VulkanDevice device, VulkanStagingBuffer staging, nint srcPtr, QuantizationType qt, int outputDim, int inputDim, out long uploadedBytes)
    {
        long bytes = Dequantize.RowByteSize(inputDim, qt) * outputDim;
        uploadedBytes = bytes;
        if (VulkanWeightImportPolicy.TryImport(device, srcPtr, bytes, out var imported))
            return imported!;
        var buf = device.AllocateDeviceLocal(bytes);
        staging.UploadBytes(srcPtr, bytes, buf);
        VulkanWeightImportPolicy.NoteStaged(srcPtr, bytes);
        return buf;
    }

    internal static unsafe VulkanDevice.Buffer UploadFloatArray(
        VulkanDevice device, VulkanStagingBuffer staging, float[] data)
    {
        long bytes = (long)data.Length * sizeof(float);
        var buf = device.AllocateDeviceLocal(bytes);
        staging.UploadFloats(data, buf);
        return buf;
    }

    public void Dispose()
    {
        TokenEmbeddingRows.Dispose();
        OutputNormWeight.Dispose();
        OutputWeight.Dispose();
        for (int i = 0; i < _layers.Length; i++)
            _layers[i].Dispose();
    }
}
