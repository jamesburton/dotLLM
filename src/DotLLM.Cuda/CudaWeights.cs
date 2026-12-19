using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda;

/// <summary>
/// Per-layer GPU weight pointers. All linear projections stored as FP16 on device.
/// </summary>
internal readonly struct CudaLayerWeights
{
    // FP16 dequantized weights on device [outputDim, inputDim] (for prefill GEMM)
    public readonly nint Q, K, V, O, Gate, Up, Down;
    // Original quantized weights on device (for decode quantized GEMV)
    public readonly nint QQuant, KQuant, VQuant, OQuant, GateQuant, UpQuant, DownQuant;
    public readonly QuantizationType QQuantType, KQuantType, VQuantType, OQuantType;
    public readonly QuantizationType GateQuantType, UpQuantType, DownQuantType;
    public readonly int QOutputDim, QInputDim, KOutputDim, KInputDim;
    public readonly int VOutputDim, VInputDim, OOutputDim, OInputDim;
    public readonly int GateOutputDim, GateInputDim, UpOutputDim, UpInputDim;
    public readonly int DownOutputDim, DownInputDim;

    // Norm weights on device (FP16)
    public readonly nint AttnNormWeight, FfnNormWeight;
    public readonly nint QNormWeight, KNormWeight; // 0 when absent
    // BitNet Sub-LN weights on device (FP16). 0 when absent (non-BitNet models).
    public readonly nint AttnSubNormWeight, FfnSubNormWeight;

    /// <summary>
    /// gpt-oss per-head attention sink logits on device (issue #365) — <b>F32</b>, one element
    /// per QUERY head, uploaded verbatim (NOT converted to FP16 like the norm weights above):
    /// every sink-aware attention kernel takes <c>const float*</c>. 0 when the layer has no
    /// <c>attn_sinks.weight</c> tensor, which is every non-gpt-oss model — and 0 makes the
    /// kernels bit-identical to their pre-#365 form.
    /// </summary>
    public readonly nint AttnSinksDevice;

    // ── Muse Glimmer (#2411) ──
    /// <summary>Raw quantized <c>attn_gate.weight</c> on device (read in place; no F16 copy). 0 on every other architecture.</summary>
    public readonly nint AttnGateQuant;
    /// <summary>F16 copy of <c>attn_gate.weight</c> for a type with no quantized GEMV (F16 / F32 fixtures); 0 when <see cref="AttnGateQuant"/> is read in place.</summary>
    public readonly nint AttnGateF16;
    /// <summary>Quant type of <see cref="AttnGateQuant"/>.</summary>
    public readonly QuantizationType AttnGateQuantType;
    /// <summary>Output rows of the gate projection (numHeads * headDim).</summary>
    public readonly int AttnGateOutputDim;
    /// <summary>Input width of the gate projection (hidden).</summary>
    public readonly int AttnGateInputDim;
    /// <summary>F16 gains of the post-attention / post-FFN sandwich norms (0 unless muse-glimmer; the Gemma forward keeps its own F32 copies).</summary>
    public readonly nint PostAttnNormWeight, PostFfnNormWeight;

    // Bias on device (FP16, 0 when absent)
    public readonly nint QBias, KBias, VBias, OBias;
    public readonly nint GateBias, UpBias, DownBias;

    // ── Fused Q/K/V projection weight (decode-only, single-call quantized GEMV) ──
    // Packed along the N (output) dim: rows 0..QOutputDim-1 = Q, then K, then V.
    // Each row is independently quantized along K, so byte-concatenating the three
    // quantized tensors yields a valid single weight in the SAME layout — every
    // existing per-row GEMV kernel works unchanged with N = QOutputDim+2*KvOutputDim.
    // 0 when fusion is not possible (mixed quant types, or quant kernel missing).
    public readonly nint QkvPacked;
    public readonly QuantizationType QkvPackedQuantType;
    public readonly int QkvPackedOutputDim; // QOutputDim + KOutputDim + VOutputDim

    // ── Fused Gate/Up projection weight (decode-only) ──
    // Packed along N: rows 0..GateOutputDim-1 = Gate, then Up.
    public readonly nint GateUpPacked;
    public readonly QuantizationType GateUpPackedQuantType;
    public readonly int GateUpPackedOutputDim; // GateOutputDim + UpOutputDim

    public CudaLayerWeights(
        nint q, int qOut, int qIn, nint k, int kOut, int kIn,
        nint v, int vOut, int vIn, nint o, int oOut, int oIn,
        nint gate, int gateOut, int gateIn, nint up, int upOut, int upIn,
        nint down, int downOut, int downIn,
        nint attnNorm, nint ffnNorm,
        nint qNorm, nint kNorm,
        nint attnSubNorm, nint ffnSubNorm,
        nint qBias, nint kBias, nint vBias, nint oBias,
        nint gateBias, nint upBias, nint downBias,
        nint qQuant, QuantizationType qQt, nint kQuant, QuantizationType kQt,
        nint vQuant, QuantizationType vQt, nint oQuant, QuantizationType oQt,
        nint gateQuant, QuantizationType gateQt, nint upQuant, QuantizationType upQt,
        nint downQuant, QuantizationType downQt,
        nint qkvPacked, QuantizationType qkvPackedQt, int qkvPackedOut,
        nint gateUpPacked, QuantizationType gateUpPackedQt, int gateUpPackedOut,
        nint attnSinks,
        nint attnGateQuant = 0, QuantizationType attnGateQt = QuantizationType.F16, int attnGateOut = 0, int attnGateIn = 0,
        nint postAttnNorm = 0, nint postFfnNorm = 0, nint attnGateF16 = 0)
    {
        AttnGateF16 = attnGateF16;
        AttnGateQuant = attnGateQuant; AttnGateQuantType = attnGateQt; AttnGateOutputDim = attnGateOut; AttnGateInputDim = attnGateIn;
        PostAttnNormWeight = postAttnNorm; PostFfnNormWeight = postFfnNorm;
        Q = q; QOutputDim = qOut; QInputDim = qIn;
        K = k; KOutputDim = kOut; KInputDim = kIn;
        V = v; VOutputDim = vOut; VInputDim = vIn;
        O = o; OOutputDim = oOut; OInputDim = oIn;
        Gate = gate; GateOutputDim = gateOut; GateInputDim = gateIn;
        Up = up; UpOutputDim = upOut; UpInputDim = upIn;
        Down = down; DownOutputDim = downOut; DownInputDim = downIn;
        AttnNormWeight = attnNorm; FfnNormWeight = ffnNorm;
        QNormWeight = qNorm; KNormWeight = kNorm;
        AttnSubNormWeight = attnSubNorm; FfnSubNormWeight = ffnSubNorm;
        AttnSinksDevice = attnSinks;
        QBias = qBias; KBias = kBias; VBias = vBias; OBias = oBias;
        GateBias = gateBias; UpBias = upBias; DownBias = downBias;
        QQuant = qQuant; QQuantType = qQt; KQuant = kQuant; KQuantType = kQt;
        VQuant = vQuant; VQuantType = vQt; OQuant = oQuant; OQuantType = oQt;
        GateQuant = gateQuant; GateQuantType = gateQt;
        UpQuant = upQuant; UpQuantType = upQt;
        DownQuant = downQuant; DownQuantType = downQt;
        QkvPacked = qkvPacked; QkvPackedQuantType = qkvPackedQt; QkvPackedOutputDim = qkvPackedOut;
        GateUpPacked = gateUpPacked; GateUpPackedQuantType = gateUpPackedQt; GateUpPackedOutputDim = gateUpPackedOut;
    }
}

/// <summary>
/// Manages all model weights on GPU. Uploads from GGUF mmap, dequantizes to FP16 on device.
/// </summary>
internal sealed class CudaWeights : IDisposable
{
    public CudaLayerWeights[] Layers { get; }

    /// <summary>
    /// Per-layer MLA weights for DeepSeek-V2/V3. Non-null iff
    /// <c>config.MlaConfig is not null</c>; entries are populated for layers
    /// whose CPU side carries an <c>Mla</c> bundle (today: every layer in pure
    /// MLA models). When non-null, the GQA Q/K/V/O slots in the matching
    /// <see cref="Layers"/> entry are zeroed and the forward dispatcher routes
    /// through <see cref="CudaMlaAttention.ForwardF16"/>.
    /// </summary>
    public CudaMlaLayerWeights[]? MlaLayers { get; }

    /// <summary>
    /// Per-layer MoE weights for Mixtral / Qwen-MoE / DeepSeek MoE. Non-null
    /// iff <c>config.Moe is not null</c>; entries are non-null for routed-MoE
    /// layers and null for dense layers (Qwen3-MoE alternates per
    /// <see cref="MoeConfig.IsMoeLayer"/>). When the entry is non-null the
    /// dense FFN slots in the matching <see cref="Layers"/> entry are zeroed
    /// and the forward dispatcher routes through
    /// <see cref="CudaMoeFfn.Forward"/>.
    /// </summary>
    public CudaMoeLayerWeights?[]? MoeLayers { get; }

    /// <summary>
    /// Per-layer Gemma-4 (DiffusionGemma AR) extras. Non-null iff
    /// <c>config.Gemma4DualFfn</c>; one entry per layer (all gemma4 layers are
    /// MoE layers). When non-null the forward routes through the gemma4 F32 path
    /// (V-from-K, weight-less V-norm, partial rope, dual dense+MoE GeGLU FFN, the
    /// five norms, custom router, per-expert down scale, layer_output_scale).
    /// The companion experts live in <see cref="MoeLayers"/>; the dense
    /// gate/up/down + norms live in the matching <see cref="Layers"/> entry.
    /// </summary>
    public CudaGemma4LayerWeights?[]? Gemma4Layers { get; }

    /// <summary>
    /// Device buffer holding the dense-YaRN ramped inverse frequencies — <c>ropeDim / 2</c>
    /// F32 values produced by <see cref="RoPE.ComputeYarnInverseFrequencies"/>, the same
    /// routine the CPU reference uses inside <c>RoPE.PrecomputeFrequencyTableYarn</c>.
    /// <c>0</c> when <see cref="DotLLM.Core.PositionEncoding.RoPEConfig.IsDenseYarnActive"/>
    /// is false, and also for MLA models — which are excluded because they never reach the
    /// kernels this buffer feeds: MLA runs a separate, table-driven RoPE path
    /// (<c>CudaTransformerModel.EnsureMlaState</c> uploads its own cos/sin tables).
    /// The RoPE kernels treat 0 as "compute frequencies from theta in-kernel", which is
    /// bit-identical to pre-#366 behaviour.
    /// <para>
    /// <b>MLA's own dense-YaRN gap is NOT addressed by #366.</b> That path builds its tables
    /// with the PLAIN <c>RoPE.PrecomputeFrequencyTable</c>, whereas the CPU MLA path uses
    /// <c>RoPE.PrecomputeFrequencyTableYarn</c> — so CUDA MLA carries the same class of
    /// CPU/CUDA divergence for DeepSeek-V2/V3 long context. Do not read the exclusion below
    /// as "already handled". Tracked in issue #430.
    /// </para>
    /// </summary>
    /// <remarks>
    /// An inverse-frequency vector rather than a position-indexed cos/sin table: it is
    /// <c>ropeDim/2</c> floats regardless of context length (no max-sequence-length sizing
    /// and no chance of an out-of-range row read), and the kernels already index by
    /// <c>positions[t]</c>. The kernel then evaluates the identical expression the CPU
    /// table stores, <c>cos/sin(pos * invFreq[i]) * mscale</c>.
    /// </remarks>
    public nint RopeYarnInvFreqDevice { get; }

    /// <summary>
    /// Dense-YaRN cos/sin multiplier (mscale) matching
    /// <see cref="DotLLM.Core.PositionEncoding.RoPEConfig.ComputeYarnMscaleMultiplier"/>.
    /// <c>1.0f</c> when YaRN is inactive — an exact IEEE identity multiply, so the
    /// non-YaRN path is unchanged bit-for-bit.
    /// </summary>
    public float RopeYarnMscale { get; }

    public nint TokenEmbedDevice { get; }
    public QuantizationType TokenEmbedQuantType { get; }

    /// <summary>
    /// Host address of an F32 token-embedding table left in the mmap'd GGUF instead of uploaded (#1183), or 0. The forward
    /// gathers the call's rows on the host and uploads them as F16 (<c>hidden x 2</c> bytes per token); the table itself
    /// never occupies VRAM. Not owned: it lives as long as the GGUF mapping.
    /// </summary>
    public nint TokenEmbedHost { get; private init; }
    public nint OutputNormWeight { get; }
    /// <summary>F16 all-ones gain of the weightless embedding RMSNorm (Muse Glimmer, #2411); 0 on every other architecture.</summary>
    public nint MuseEmbedUnitGain { get; private init; }
    public nint OutputWeight { get; }
    public int OutputOutputDim { get; }
    public int OutputInputDim { get; }
    public nint OutputWeightQuant { get; }
    public QuantizationType OutputQuantType { get; }

    private readonly List<nint> _allAllocations = new();
    private CudaWeightArena? _arena;

    /// <summary>Bytes of weights packed into the arena (#1211); 0 when it is off or unsupported.</summary>
    internal long ArenaUsedBytes => _arena?.UsedBytes ?? 0;

    private CudaWeights(CudaLayerWeights[] layers, nint tokenEmbed, QuantizationType tokenEmbedQt,
                          nint outputNorm, nint outputWeight, int outputOutDim, int outputInDim,
                          nint outputWeightQuant, QuantizationType outputQt,
                          List<nint> allocs,
                          CudaMlaLayerWeights[]? mlaLayers,
                          CudaMoeLayerWeights?[]? moeLayers,
                          CudaGemma4LayerWeights?[]? gemma4Layers,
                          nint ropeYarnInvFreq, float ropeYarnMscale)
    {
        RopeYarnInvFreqDevice = ropeYarnInvFreq;
        RopeYarnMscale = ropeYarnMscale;
        Layers = layers;
        TokenEmbedDevice = tokenEmbed;
        TokenEmbedQuantType = tokenEmbedQt;
        OutputNormWeight = outputNorm;
        OutputWeight = outputWeight;
        OutputOutputDim = outputOutDim;
        OutputInputDim = outputInDim;
        OutputWeightQuant = outputWeightQuant;
        OutputQuantType = outputQt;
        _allAllocations = allocs;
        MlaLayers = mlaLayers;
        MoeLayers = moeLayers;
        Gemma4Layers = gemma4Layers;
    }

    /// <summary>
    /// Uploads weights from CPU (GGUF mmap) to GPU. Quantized weights are
    /// dequantized to FP16 on-device to avoid transferring the larger FP16 data over PCIe.
    /// </summary>
    /// <param name="cpuWeights">CPU-side weights (mmap'd from GGUF).</param>
    /// <param name="config">Model configuration.</param>
    /// <param name="kernels">Loaded PTX kernels for dequantization.</param>
    /// <param name="stream">CUDA stream for async uploads.</param>
    /// <param name="numGpuLayers">Number of layers to upload. -1 = all layers.
    /// When less than total layers (hybrid mode), output norm and LM head are skipped
    /// since the CPU handles final projection.</param>
    /// <param name="firstLayer">
    /// First layer index (0-based) in <paramref name="cpuWeights"/> to upload.
    /// Layers <c>firstLayer..(firstLayer+layerCount-1)</c> are uploaded.
    /// The resulting <see cref="Layers"/> array is always 0-based regardless of
    /// <paramref name="firstLayer"/>. Used by the Vulkan+CUDA split to avoid uploading
    /// the Vulkan-resident layers to CUDA VRAM. Default 0 = upload from the beginning.
    /// </param>
    /// <param name="skipTokenEmbed">
    /// When <c>true</c>, the token-embedding table is not uploaded and <see cref="TokenEmbedDevice"/>
    /// stays 0. Used by a non-first pipeline stage (<c>CudaPipelineTransformerModel</c>), which is only
    /// ever seeded from a previous stage's hidden state and never gathers embeddings — saves the
    /// vocab × hidden table (FP16 when bulk-dequanted, raw-quant when a per-row lookup kernel exists)
    /// plus the transient upload. The owning stage must never launch an embedding lookup.
    /// </param>
    /// <param name="onHostTensorUploaded">
    /// Optional direct-to-device streaming hook. When non-null, it is invoked with each
    /// per-layer linear-projection HOST pointer (Q/K/V/O and dense Gate/Up/Down) right
    /// after that tensor's synchronous host→device copy completes, so the caller can free
    /// the host scratch buffer immediately instead of holding the whole host weight set
    /// until upload finishes — roughly halving the transient CPU-RAM peak. The callback is
    /// expected to free only its own owned host allocations and ignore mmap views (see
    /// <see cref="TransformerWeights.TryReleaseOwnedHostAllocation"/>). It is NOT invoked for
    /// the token-embedding table or LM head (which may alias each other via tied embeddings)
    /// nor for MoE / MLA / Gemma-4 layers (uploaded by dedicated loaders). Null (the default)
    /// preserves the legacy batch behavior: all host buffers stay resident until the caller
    /// disposes <paramref name="cpuWeights"/>. The caller MUST pass null whenever it retains
    /// <paramref name="cpuWeights"/> for a CPU-side forward.
    /// </param>
    /// <param name="hostTokenEmbed">
    /// Leave an F32 token-embedding table in the mmap and expose it as <see cref="TokenEmbedHost"/> (#1183). Only for a
    /// caller whose forward gathers host embeddings; ignored for any other table type.
    /// </param>
    /// <param name="hostMoeLayer">
    /// Optional predicate over the GLOBAL layer index: true keeps that MoE layer's routed experts in the mmap'd GGUF
    /// for the CPU leg (<c>--cpu-moe</c> / <c>--n-cpu-moe</c>, #1187) instead of uploading them. Null uploads every expert.
    /// </param>
    /// <param name="skipOutputHead">
    /// When <c>true</c>, the output norm + LM head (and the head's quantized decode copy) are not
    /// uploaded even though this window reaches the last layer, exactly as if the window stopped
    /// short of it. For a caller that applies the head elsewhere — the layer-cycling perplexity
    /// windows, which always run the head on the host so that logits are produced for every row
    /// (issue #395) — the head is otherwise pure dead VRAM on the one window that happens to contain
    /// the final layer, enough to OOM the last window of a cycle whose earlier windows all fit.
    /// Measured per-window on Llama-3.2-1B-Q8_0 via <c>cuMemGetInfo_v2</c> around the same window
    /// built both ways: <b>268 MiB</b>, matching the <c>vocab x hidden</c> arithmetic for the raw
    /// quantized copy (no FP16 copy is made when a GEMV kernel is loaded for the head's quant type).
    /// It scales with <c>vocab x hidden</c>, so it is materially larger on a 27-30B model. Default
    /// <c>false</c> preserves the existing "final window owns the head" behavior.
    /// </param>
    public static CudaWeights LoadFromGguf(TransformerWeights cpuWeights, ModelConfig config,
                                              CudaKernels kernels, nint stream,
                                              int numGpuLayers = -1, int firstLayer = 0,
                                              bool skipTokenEmbed = false,
                                              Action<nint>? onHostTensorUploaded = null,
                                              Func<int, bool>? hostMoeLayer = null,
                                              bool hostTokenEmbed = false,
                                              bool skipOutputHead = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(firstLayer);
        // Dense Gemma-4 (E2B/E4B, #734) runs only on the whole-model CudaTransformerModel Gemma-4 forward; a layer
        // window (hybrid / pipeline split) cannot host PLE inputs or cross-window shared-KV donors.
        if (config.IsGemma4DensePle && (firstLayer != 0 || (numGpuLayers >= 0 && numGpuLayers < config.NumLayers)))
            throw new NotSupportedException(
                "The Gemma-4 dense variant (PLE + shared KV) cannot be split across devices/pipeline stages on CUDA.");
        int layerCount = numGpuLayers < 0
            ? config.NumLayers - firstLayer
            : Math.Min(numGpuLayers, config.NumLayers - firstLayer);
        // isHybrid: this upload does NOT own the output norm + LM head, because either it covers
        // only a contiguous slice of the full model (the caller owns the tail), or the caller has
        // said outright that it applies the head itself (skipOutputHead).
        bool isHybrid = (firstLayer + layerCount) < config.NumLayers || skipOutputHead;

        // #509: pinned, chunked, double-buffered H2D staging for the large weight tensors.
        // OPT-IN and OFF by default (DOTLLM_CUDA_PINNED_UPLOAD=1) because no available host can
        // measure the benefit yet — see CudaWeightUploadStaging's remarks. Opening the scope pins
        // nothing either way: the 2 x 64 MiB chunk pair is allocated lazily by the first transfer
        // big enough to benefit and freed deterministically when this scope is disposed, so a load
        // that never stages never page-locks a byte. Declared before the try so it unwinds after
        // `allocs`.
        using var uploadStaging = CudaWeightUploadStaging.BeginScope();

        var allocs = new List<nint>();
        // #1211: model-lifetime tensors are packed into one arena instead of one cuMemAlloc each (2 MiB rounding).
        var arena = CudaWeightArena.Begin();
        // #383: `allocs` already tracked every device buffer this method (and the MLA/MoE/
        // Gemma4 per-layer loaders below, which share this same list by reference) allocates —
        // it just was never used to clean up on a mid-load throw (device OOM, a corrupt tensor).
        // This method does not own `kernels`/`stream` (caller-supplied via LoadFromGguf's
        // parameters) — only the device buffers it allocates are its responsibility here; the
        // caller's own factory method is responsible for context/stream/cublas/kernels cleanup.
        try
        {

        // Token embeddings — upload in original format if a per-row embedding lookup
        // kernel exists for it (saves the FP16 expansion of a vocab×hidden table).
        // Otherwise dequant the entire table to FP16 at load time (one-time cost,
        // costs vocab×hidden×2 bytes of VRAM — 1.16 GiB on Qwen3-8B Q4_K_M).
        // K-quant variants need hidden % 256 == 0; HasEmbeddingLookup gates this.
        // A non-first pipeline stage never gathers (seeded from a previous stage's
        // hidden state), so it skips the table entirely — TokenEmbedDevice stays 0.
        nint tokenEmbed = 0;
        var tokenEmbedQt = cpuWeights.TokenEmbedQuantType;
        // Env-var escape hatch (matches DOTLLM_DISABLE_MMQ_* convention) — forces
        // the legacy bulk-dequant path even when a per-row kernel exists. Used
        // for A/B perf comparison and as a fallback if a per-row kernel ever
        // misbehaves on a new model.
        bool disablePerRowEmbed = Environment.GetEnvironmentVariable("DOTLLM_DISABLE_EMBED_ROWLOOKUP") == "1";
        nint tokenEmbedHost = 0;
        if (skipTokenEmbed)
        {
            // Nothing to upload.
        }
        else if (hostTokenEmbed && tokenEmbedQt == QuantizationType.F32)
        {
            // #1183: 1.15 GiB of VRAM for Flint's F32 table, of which a token reads 8 KiB. llama.cpp keeps it on the host too.
            tokenEmbedHost = cpuWeights.TokenEmbedWeight;
        }
        else if (!disablePerRowEmbed && kernels.HasEmbeddingLookup(tokenEmbedQt, config.HiddenSize))
        {
            long embedBytes = Dequantize.RowByteSize(config.HiddenSize, tokenEmbedQt) * config.VocabSize;
            tokenEmbed = AllocAndUpload(cpuWeights.TokenEmbedWeight, embedBytes, allocs);
        }
        else
        {
            // No per-row kernel (e.g. Q4_0, or K-quant with hidden not a multiple
            // of 256) — dequant the entire table to FP16 once at load.
            tokenEmbed = UploadAndDequant(cpuWeights.TokenEmbedWeight, tokenEmbedQt,
                config.VocabSize, config.HiddenSize, allocs, kernels, stream, "token embedding table");
            tokenEmbedQt = QuantizationType.F16;
        }

        // Output norm + LM head: skip in hybrid mode (CPU handles final norm + LM head)
        nint outputNorm = 0;
        nint outputWeight = 0;
        nint outputWeightQuant = 0;

        if (!isHybrid)
        {
            // Output norm (float[] → FP16)
            outputNorm = UploadNormWeight(cpuWeights.OutputNormWeight, allocs, kernels, stream);

            // LM head — too large for the per-projection dequant scratch (vocabSize × hiddenSize).
            // Create a persistent FP16 copy unless the runtime has a loaded
            // quantized GEMV implementation for this type.
            bool lmHeadHasGemv = kernels.HasLoadedQuantizedGemv(cpuWeights.OutputQuantType);
            outputWeight = (!IsQuantized(cpuWeights.OutputQuantType) || !lmHeadHasGemv)
                ? UploadAndDequant(cpuWeights.OutputWeight, cpuWeights.OutputQuantType,
                    cpuWeights.OutputOutputDim, cpuWeights.OutputInputDim, allocs, kernels, stream, "LM head")
                : 0;
        }

        // Per-layer weights — skip persistent FP16 copies only for types with loaded
        // quantized GEMV kernels. These can dequant on-the-fly into
        // a scratch buffer for prefill GEMM, and use the GEMV kernel directly for decode.
        // All other types keep a persistent FP16 copy.
        // In hybrid mode, only upload the first layerCount layers.
        var layers = new CudaLayerWeights[layerCount];

        // MLA / MoE side-tables. Non-null iff the model declares the matching config.
        // Per-layer entries are populated for layers whose CPU side carries an Mla / Moe
        // bundle (Qwen3-MoE-style alternating layouts leave non-MoE layers null).
        bool hasMla = config.MlaConfig is not null;
        bool hasMoe = config.Moe is not null;
        // Gemma-4 is a dual-FFN MoE: every layer carries BOTH a dense gate/up/down
        // (the "shared expert") AND a 128-expert MoE. The dense slots must still be
        // uploaded (unlike pure-MoE Qwen/DeepSeek layers, which zero them), so the
        // dense-FFN upload is gated on `isMoeLayer && !isGemma4` below.
        bool hasGemma4 = config.Gemma4DualFfn;
        var mlaLayers = hasMla ? new CudaMlaLayerWeights[layerCount] : null;
        var moeLayers = hasMoe ? new CudaMoeLayerWeights?[layerCount] : null;
        var gemma4Layers = hasGemma4 ? new CudaGemma4LayerWeights?[layerCount] : null;

        for (int i = 0; i < layerCount; i++)
        {
            // cpuWeights.Layers is indexed globally; layers array is 0-based (local to this CUDA slice).
            int globalLayer = firstLayer + i;
            ref readonly var lw = ref cpuWeights.Layers[globalLayer];

            // MLA layers do NOT carry GQA Q/K/V tensors — those slots are zero on
            // the CPU side. Skip the GQA upload path entirely; CudaMlaWeightsLoader
            // owns the q_a/q_b/kv_a/kv_b/o uploads. Norms still come from the
            // shared CPU layer (AttnNorm/FfnNorm); MLA's internal AttnNorm pointer
            // duplicates these tiny buffers for kernel-call convenience.
            bool isMlaLayer = lw.Mla is not null;
            // MoE layers do NOT carry dense gate/up/down tensors — those slots are
            // zero on the CPU side. The MoE loader uploads per-expert projections
            // into separate device allocations.
            bool isMoeLayer = lw.Moe is not null;
            // Gemma-4 layers ARE MoE layers but ALSO carry a dense gate/up/down
            // ("shared expert") that must be uploaded into the standard dense slots.
            bool isGemma4Layer = lw.Gemma4 is not null;
            // V-from-K (gemma4 global layers): no attn_v.weight — the V slot is 0
            // on the CPU side and the forward copies the raw K projection into V.
            bool vFromK = isGemma4Layer && lw.Gemma4!.VFromK;
            // Gemma-4 dense shared-KV layer (E2B/E4B trailing layers): the CPU loader leaves K/V unloaded.
            bool sharedKv = isGemma4Layer && lw.KWeight == 0;

            nint q = 0, k = 0, v = 0, o = 0;
            nint qQuant = 0, kQuant = 0, vQuant = 0, oQuant = 0;
            nint qkvPacked = 0; QuantizationType qkvPackedQt = QuantizationType.F16; int qkvPackedOut = 0;
            nint qBias = 0, kBias = 0, vBias = 0, oBias = 0;
            nint qNorm = 0, kNorm = 0;
            if (!isMlaLayer)
            {
                q = SkipFp16(lw.QQuantType, kernels) ? 0 : UploadAndDequant(lw.QWeight, lw.QQuantType, lw.QOutputDim, lw.QInputDim, allocs, kernels, stream, $"layer {globalLayer} Q projection");
                k = (sharedKv || SkipFp16(lw.KQuantType, kernels)) ? 0 : UploadAndDequant(lw.KWeight, lw.KQuantType, lw.KOutputDim, lw.KInputDim, allocs, kernels, stream, $"layer {globalLayer} K projection");
                // V-from-K (gemma4 global layers): no attn_v.weight — leave V slots 0;
                // the gemma4 forward copies the raw K projection into V.
                v = (vFromK || sharedKv || SkipFp16(lw.VQuantType, kernels)) ? 0 : UploadAndDequant(lw.VWeight, lw.VQuantType, lw.VOutputDim, lw.VInputDim, allocs, kernels, stream, $"layer {globalLayer} V projection");
                o = SkipFp16(lw.OQuantType, kernels) ? 0 : UploadAndDequant(lw.OWeight, lw.OQuantType, lw.OOutputDim, lw.OInputDim, allocs, kernels, stream, $"layer {globalLayer} O projection");

                // ── Upload raw quantized Q/K/V weights ──
                // When fusion is possible (shared quant type + input dim, GEMV kernel exists),
                // allocate ONE packed device buffer and upload Q/K/V directly into it at the
                // appropriate row offsets. The per-tensor pointers (qQuant/kQuant/vQuant) are
                // then slices into the packed buffer — bit-identical layout, zero data copy,
                // and the per-tensor row-iterating consumers (Project, ProjectGpu, MMQ GEMV)
                // work unchanged because they only read `outputDim` rows starting at the
                // given pointer. Saves ~`(qOut+kOut+vOut)*rowBytes` per layer of VRAM that
                // was previously double-stored. Only the packed allocation is in `allocs`.
                // Skip packing on V-from-K layers — there is no V tensor to pack.
                if (!CudaKernels.DisablePackedQkv && !vFromK && !sharedKv)
                {
                    (qkvPacked, qkvPackedQt, qkvPackedOut,
                     qQuant, kQuant, vQuant) = TryUploadPackedThree(
                        lw.QWeight, lw.QQuantType, lw.QOutputDim, lw.QInputDim,
                        lw.KWeight, lw.KQuantType, lw.KOutputDim, lw.KInputDim,
                        lw.VWeight, lw.VQuantType, lw.VOutputDim, lw.VInputDim,
                        allocs, kernels);
                }
                if (qkvPacked == 0)
                {
                    // Fusion not possible — fall back to per-tensor uploads (separate allocations).
                    qQuant = UploadQuantized(lw.QWeight, lw.QQuantType, lw.QOutputDim, lw.QInputDim, allocs);
                    kQuant = sharedKv ? 0 : UploadQuantized(lw.KWeight, lw.KQuantType, lw.KOutputDim, lw.KInputDim, allocs);
                    vQuant = (vFromK || sharedKv) ? 0 : UploadQuantized(lw.VWeight, lw.VQuantType, lw.VOutputDim, lw.VInputDim, allocs);
                }

                oQuant = UploadQuantized(lw.OWeight, lw.OQuantType, lw.OOutputDim, lw.OInputDim, allocs);

                qBias = UploadBias(lw.QBias, allocs, kernels, stream);
                kBias = UploadBias(lw.KBias, allocs, kernels, stream);
                vBias = UploadBias(lw.VBias, allocs, kernels, stream);
                oBias = UploadBias(lw.OBias, allocs, kernels, stream);
                qNorm = lw.QNormWeight is not null ? UploadNormWeight(lw.QNormWeight, allocs, kernels, stream) : 0;
                kNorm = lw.KNormWeight is not null ? UploadNormWeight(lw.KNormWeight, allocs, kernels, stream) : 0;

                // Direct-to-device streaming: every host→device copy of the attention
                // projections above is HOST-SYNCHRONOUS (via AllocAndUpload / UploadQuantized /
                // TryUploadPackedThree — either the plain cuMemcpyHtoD_v2 or, for tensors over one
                // chunk, the #509 pinned staging path, which likewise does not return until the
                // host source is consumed and both DMA streams are drained). The on-device dequant
                // kernels queued on `stream` read the uploaded
                // DEVICE buffers only — never these host pointers — so the host scratch is safe
                // to free now, before the final cuStreamSynchronize. Each owned host buffer is
                // read exactly once in this block (F32 upcasts via UploadAndDequant; I2_S via the
                // packed/quantized upload), so freeing here cannot race a later read. The callback
                // frees only owned allocations and ignores mmap views. V is 0 on V-from-K layers,
                // which the callback treats as a no-op.
                if (onHostTensorUploaded is not null)
                {
                    onHostTensorUploaded(lw.QWeight);
                    onHostTensorUploaded(lw.KWeight);
                    onHostTensorUploaded(lw.VWeight);
                    onHostTensorUploaded(lw.OWeight);
                }
            }

            nint gate = 0, up = 0, down = 0;
            nint gateQuant = 0, upQuant = 0, downQuant = 0;
            nint gateUpPacked = 0; QuantizationType gateUpPackedQt = QuantizationType.F16; int gateUpPackedOut = 0;
            nint gateBias = 0, upBias = 0, downBias = 0;
            // Gemma-4 layers ARE MoE layers but carry a dense gate/up/down ("shared
            // expert") that must be uploaded into the standard dense slots. Run the
            // dense upload for non-MoE layers AND for gemma4 layers.
            if (!isMoeLayer || isGemma4Layer)
            {
                gate = SkipFp16(lw.GateQuantType, kernels) ? 0 : UploadAndDequant(lw.GateWeight, lw.GateQuantType, lw.GateOutputDim, lw.GateInputDim, allocs, kernels, stream, $"layer {globalLayer} Gate projection");
                up = SkipFp16(lw.UpQuantType, kernels) ? 0 : UploadAndDequant(lw.UpWeight, lw.UpQuantType, lw.UpOutputDim, lw.UpInputDim, allocs, kernels, stream, $"layer {globalLayer} Up projection");
                down = SkipFp16(lw.DownQuantType, kernels) ? 0 : UploadAndDequant(lw.DownWeight, lw.DownQuantType, lw.DownOutputDim, lw.DownInputDim, allocs, kernels, stream, $"layer {globalLayer} Down projection");

                // ── Upload raw quantized Gate/Up weights (same packing strategy as Q/K/V) ──
                if (!CudaKernels.DisablePackedGateUp)
                {
                    (gateUpPacked, gateUpPackedQt, gateUpPackedOut,
                     gateQuant, upQuant) = TryUploadPackedTwo(
                        lw.GateWeight, lw.GateQuantType, lw.GateOutputDim, lw.GateInputDim,
                        lw.UpWeight, lw.UpQuantType, lw.UpOutputDim, lw.UpInputDim,
                        allocs, kernels);
                }
                if (gateUpPacked == 0)
                {
                    gateQuant = UploadQuantized(lw.GateWeight, lw.GateQuantType, lw.GateOutputDim, lw.GateInputDim, allocs);
                    upQuant = UploadQuantized(lw.UpWeight, lw.UpQuantType, lw.UpOutputDim, lw.UpInputDim, allocs);
                }

                downQuant = UploadQuantized(lw.DownWeight, lw.DownQuantType, lw.DownOutputDim, lw.DownInputDim, allocs);

                gateBias = UploadBias(lw.GateBias, allocs, kernels, stream);
                upBias = UploadBias(lw.UpBias, allocs, kernels, stream);
                downBias = UploadBias(lw.DownBias, allocs, kernels, stream);

                // Stream-free the dense FFN host scratch (same safety argument as the
                // attention block above). Restricted to genuinely-dense layers: a Gemma-4
                // layer is `isMoeLayer` yet also uploads dense slots, but it retains its CPU
                // weights for the host LM head, so `onHostTensorUploaded` is null for it and
                // this never runs. Pure-MoE layers zero these slots and are handled by the
                // MoE loader, so they are excluded by `!isMoeLayer`.
                if (onHostTensorUploaded is not null && !isMoeLayer)
                {
                    onHostTensorUploaded(lw.GateWeight);
                    onHostTensorUploaded(lw.UpWeight);
                    onHostTensorUploaded(lw.DownWeight);
                }
            }

            nint attnNorm = UploadNormWeight(lw.AttnNormWeight, allocs, kernels, stream);
            nint ffnNorm = UploadNormWeight(lw.FfnNormWeight, allocs, kernels, stream);

            // BitNet Sub-LN weights (F32 → FP16). 0 when absent (non-BitNet models).
            nint attnSubNorm = lw.AttnSubNormWeight is not null ? UploadNormWeight(lw.AttnSubNormWeight, allocs, kernels, stream) : 0;
            nint ffnSubNorm = lw.FfnSubNormWeight is not null ? UploadNormWeight(lw.FfnSubNormWeight, allocs, kernels, stream) : 0;

            // gpt-oss per-head attention sinks (issue #365), from the layer's
            // `attn_sinks.weight` GGUF tensor (bound CPU-side to TransformerLayerWeights.AttnSinks).
            // Uploaded as RAW F32 — the sink-aware attention kernels take `const float*`, so this
            // deliberately does NOT go through UploadNormWeight (which converts to FP16).
            // Placed here, outside the MLA/MoE conditionals above, so it is reached for every
            // layer shape — gpt-oss has a MoE FFN but standard GQA attention.
            // 0 for every model without the tensor, which keeps the kernels bit-identical.
            nint attnSinks = lw.AttnSinks is not null ? UploadF32Vector(lw.AttnSinks, allocs) : 0;

            // Muse Glimmer (#2411): the gated-attention projection is read in place from its quantized blocks; the sandwich-norm gains
            // go up as F16 (the generic body's norm kernels read F16 gains). Both stay 0 on every other architecture.
            nint attnGateQuant = 0, attnGateF16 = 0; int attnGateOut = 0, attnGateIn = 0; nint postAttnNorm = 0, postFfnNorm = 0;
            if (config.MuseGlimmer is not null)
            {
                attnGateQuant = UploadQuantized(lw.AttnGateWeight, lw.AttnGateQuantType, lw.AttnGateOutputDim, lw.AttnGateInputDim, allocs);
                attnGateF16 = SkipFp16(lw.AttnGateQuantType, kernels) ? 0 : UploadAndDequant(lw.AttnGateWeight, lw.AttnGateQuantType, lw.AttnGateOutputDim, lw.AttnGateInputDim, allocs, kernels, stream, $"layer {globalLayer} attn_gate projection");
                attnGateOut = lw.AttnGateOutputDim; attnGateIn = lw.AttnGateInputDim;
                postAttnNorm = UploadNormWeight(lw.PostAttnNormWeight!, allocs, kernels, stream);
                postFfnNorm = UploadNormWeight(lw.PostFfnNormWeight!, allocs, kernels, stream);
            }

            layers[i] = new CudaLayerWeights(
                q, lw.QOutputDim, lw.QInputDim, k, lw.KOutputDim, lw.KInputDim,
                v, lw.VOutputDim, lw.VInputDim, o, lw.OOutputDim, lw.OInputDim,
                gate, lw.GateOutputDim, lw.GateInputDim, up, lw.UpOutputDim, lw.UpInputDim,
                down, lw.DownOutputDim, lw.DownInputDim,
                attnNorm, ffnNorm, qNorm, kNorm,
                attnSubNorm, ffnSubNorm,
                qBias, kBias, vBias, oBias, gateBias, upBias, downBias,
                qQuant, lw.QQuantType, kQuant, lw.KQuantType,
                vQuant, lw.VQuantType, oQuant, lw.OQuantType,
                gateQuant, lw.GateQuantType, upQuant, lw.UpQuantType,
                downQuant, lw.DownQuantType,
                qkvPacked, qkvPackedQt, qkvPackedOut,
                gateUpPacked, gateUpPackedQt, gateUpPackedOut,
                attnSinks,
                attnGateQuant, lw.AttnGateQuantType, attnGateOut, attnGateIn, postAttnNorm, postFfnNorm, attnGateF16);

            if (isMlaLayer)
            {
                // GGUF source: raw quant view present → upload Q4_K bytes directly
                // (~140 MB for V2-Lite, vs ~1.4 GB F16). Safetensors source: no
                // raw view → fall back to F32→F16 cast as before.
                mlaLayers![i] = lw.Mla!.HasRawQuantView
                    ? CudaMlaWeightsLoader.LoadLayerQuant(lw, config.HiddenSize, lw.OQuantType, allocs)
                    : CudaMlaWeightsLoader.LoadLayerF16(lw, config.HiddenSize, allocs);
            }
            if (isGemma4Layer)
            {
                // Gemma-4 dual-FFN MoE: host-dequant the fused gate_up bank into
                // separate F32 gate/up per-expert banks + the down bank with the
                // per-expert down scale folded in, plus the gemma4 per-layer extras
                // (five F32 norms, router scale with 1/√H folded, layer_output_scale,
                // V-from-K flag). The experts reuse the F32 CudaMoeFfn routed path
                // (GeGLU substituted for SwiGLU by the gemma4 FFN helper).
                if (!isMoeLayer)
                {
                    // Dense variant (E2B/E4B, #734): no experts; norms + PLE injection weights only.
                    gemma4Layers![i] = CudaGemma4WeightsLoader.LoadDenseLayer(lw, config, allocs);
                }
                else
                {
                    var (extras, g4Moe) = CudaGemma4WeightsLoader.LoadLayer(lw, config, allocs);
                    gemma4Layers![i] = extras;
                    moeLayers![i] = g4Moe;
                }
            }
            else if (isMoeLayer)
            {
                // BitNet-ternary (I2_S) MoE (identity-MoTE, issue #246): per-expert packed-trit
                // banks + per-expert absmean scales + per-expert FFN Sub-LN, dispatched through
                // CudaMoeFfn's BitNetI2S precision branch. Checked FIRST — a BitNet-MoE layer's
                // W1/W2/W3 F32 arrays are empty (Array.Empty<nint>()) and its raw-quant-view
                // fields are unset, so falling through to LoadLayer/LoadLayerQuant below would
                // throw or upload garbage.
                if (lw.Moe!.IsBitNetI2S)
                {
                    moeLayers![i] = CudaMoeWeightsLoader.LoadLayerBitNetI2S(lw, allocs, config.NormEpsilon);
                }
                else
                {
                    // GGUF source with raw quant view → upload Q4_K bytes per expert
                    // (~26 GB at full V2-Lite Q4_K_M scale; the next perf milestone
                    // is grouped-GEMM compaction). Safetensors source → F32 path.
                    bool host = hostMoeLayer?.Invoke(globalLayer) == true;
                    if (host && !lw.Moe!.HasRawQuantView)
                        throw new NotSupportedException(
                            $"--cpu-moe needs the routed experts as a raw GGUF quant view (layer {globalLayer} has none).");
                    moeLayers![i] = lw.Moe!.HasRawQuantView
                        ? CudaMoeWeightsLoader.LoadLayerQuant(lw, allocs, host)
                        : CudaMoeWeightsLoader.LoadLayer(lw, allocs);
                }
            }
        }

        // Sync to ensure all uploads are complete
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();

        // LM head quantized copy for decode (skip in hybrid mode — CPU handles LM head)
        if (!isHybrid)
        {
            outputWeightQuant = UploadQuantized(cpuWeights.OutputWeight, cpuWeights.OutputQuantType,
                cpuWeights.OutputOutputDim, cpuWeights.OutputInputDim, allocs);
        }

        // Dense-YaRN inverse frequencies (#366). The CUDA RoPE kernels previously derived
        // every frequency from theta alone, silently dropping rope.scaling.* — for gpt-oss
        // (yarn, factor=32, orig_ctx=4096) that is wrong from position 0, because YaRN's
        // mscale multiplies cos AND sin at every position. Mirrors the CPU gate in
        // TransformerModel.BuildFromPrebuiltWeightsInternal: dense path only (MLA models
        // carry their own YaRN cos/sin tables through CudaTransformerModel's MLA state).
        var (ropeYarnInvFreq, ropeYarnMscale) = UploadDenseYarnInvFreq(config, cpuWeights.RopeFreqFactors, allocs);

        // Muse Glimmer (#2411): unit F16 gain for the weightless embedding RMSNorm (hidden halves, 1.0).
        nint museEmbedUnitGain = config.MuseGlimmer is not null ? UploadNormWeight(Enumerable.Repeat(1.0f, config.HiddenSize).ToArray(), allocs, kernels, stream) : 0;

        CudaWeightArena.End();
        return new CudaWeights(layers, tokenEmbed, tokenEmbedQt,
            outputNorm, outputWeight, cpuWeights.OutputOutputDim, cpuWeights.OutputInputDim,
            outputWeightQuant, cpuWeights.OutputQuantType, allocs,
            mlaLayers, moeLayers, gemma4Layers,
            ropeYarnInvFreq, ropeYarnMscale)
        {
            TokenEmbedHost = tokenEmbedHost,
            MuseEmbedUnitGain = museEmbedUnitGain,
            _arena = arena,
        };
        }
        catch
        {
            CudaWeightArena.End();
            // Best-effort drain of any pending async H2D copies (several upload helpers above
            // use cuMemcpyHtoDAsync_v2 on `stream`) before freeing the buffers they target.
            try { CudaDriverApi.cuStreamSynchronize(stream); } catch { /* already failing */ }

            for (int i = allocs.Count - 1; i >= 0; i--)
                FreeDeviceIfNonZero(allocs[i]);
            arena?.Dispose();
            throw;
        }
    }

    private static void FreeDeviceIfNonZero(nint ptr)
    {
        if (ptr != 0) CudaDriverApi.cuMemFree_v2(ptr);
    }

    /// <summary>
    /// Computes and uploads the dense-YaRN ramped inverse frequencies for
    /// <paramref name="config"/>, returning the device pointer and the companion mscale
    /// multiplier. Returns <c>(0, 1.0f)</c> — the "no scaling" sentinel the RoPE kernels
    /// treat as bit-identical to their pre-#366 behaviour — when the model has no dense
    /// YaRN scaling.
    /// </summary>
    /// <remarks>
    /// The ramp math is NOT reimplemented here: it comes from
    /// <see cref="RoPE.ComputeYarnInverseFrequencies"/>, the same routine the CPU reference
    /// path uses inside <c>RoPE.PrecomputeFrequencyTableYarn</c>, and the mscale convention
    /// comes from <see cref="DotLLM.Core.PositionEncoding.RoPEConfig.ComputeYarnMscaleMultiplier"/>.
    /// Both are shared with the CPU so the two backends cannot drift.
    /// The allocation is appended to <paramref name="allocs"/> (the #383 ledger), so it is
    /// released both by the mid-load failure unwind and by <see cref="Dispose"/>.
    /// </remarks>
    private static (nint InvFreqDevice, float Mscale) UploadDenseYarnInvFreq(
        ModelConfig config, float[]? ropeFreqFactors, List<nint> allocs)
    {
        var (invFreq, mscale) = UploadDenseYarnInvFreqCore(config, ropeFreqFactors, allocs);
        // Granite with only an attention multiplier: the generic attention kernels hard-code 1/sqrt(head_dim), so the
        // multiplier rides on the RoPE cos/sin scale (applied to Q and K in every RoPE call site; scores x mscale^2).
        if (config.GraniteScalarsFoldIntoRope)
            mscale *= config.GraniteAttentionRopeMscale;
        return (invFreq, mscale);
    }

    private static unsafe (nint InvFreqDevice, float Mscale) UploadDenseYarnInvFreqCore(
        ModelConfig config, float[]? ropeFreqFactors, List<nint> allocs)
    {
        // Mistral-3 / Ministral-3 attention temperature (#743) scales Q after RoPE per position; no CUDA
        // kernel implements it yet (needs a PTX rebuild on the CUDA box). Refuse loudly rather than run
        // with silently wrong attention at long context. CPU and Vulkan implement it.
        if (config.AttnTemperatureScale != 0f)
            throw new NotSupportedException(
                "Mistral-3 attention temperature scaling (attention.temperature_scale) is not implemented on the "
                + "CUDA backend yet (issue #743: CPU and Vulkan honour it). Use --device cpu or vulkan for this model.");

        // Dense llama3-style rope_freqs.weight (#743): the same per-pair inverse-frequency
        // device buffer carries it (angle = pos * theta^(-2i/d) / factor[i], mscale 1), so every
        // RoPE kernel call site that already forwards this pointer picks it up with no kernel
        // change. Gemma-3/4 (separate global table) and MLA are excluded by Select.
        if (config.MlaConfig is null && config.RoPEConfig is DotLLM.Core.PositionEncoding.RoPEConfig frope)
        {
            int fDim = frope.DimensionCount != 0 ? frope.DimensionCount : config.HeadDim;
            if (fDim > 0 && fDim % 2 == 0
                && DotLLM.Models.Architectures.DenseRopeFreqFactors.Select(config, ropeFreqFactors, fDim) is { } factors)
            {
                int fHalf = fDim / 2;
                float[] inv = new float[fHalf];
                for (int i = 0; i < fHalf; i++)
                    inv[i] = 1.0f / (MathF.Pow(frope.Theta, 2.0f * i / fDim) * factors[i]);
                nint fDev;
                unsafe
                {
                    fixed (float* fp = inv)
                        fDev = AllocAndUpload((nint)fp, (long)fHalf * sizeof(float), allocs);
                }
                return (fDev, 1.0f);
            }
        }

        // MLA is excluded because it never consumes the kernels this buffer feeds — it runs
        // a separate, table-driven RoPE path whose cos/sin tables CudaTransformerModel
        // uploads itself. NOT because MLA's YaRN is already handled: that path calls the
        // PLAIN RoPE.PrecomputeFrequencyTable (CudaTransformerModel.cs, EnsureMlaState),
        // while the CPU MLA path calls RoPE.PrecomputeFrequencyTableYarn
        // (TransformerModel.cs, the MlaConfig.RopeScalingFactor branch). CUDA MLA therefore
        // has the SAME class of CPU/CUDA divergence #366 closes for the dense path, and it
        // remains OPEN — tracked in issue #430. Wiring it here would be wrong (different
        // kernels); it needs the MLA table build to switch routines.
        if (config.MlaConfig is not null) return (0, 1.0f);
        if (config.RoPEConfig is not DotLLM.Core.PositionEncoding.RoPEConfig rope) return (0, 1.0f);
        if (!rope.IsDenseYarnActive) return (0, 1.0f);

        // Same rope-width derivation as the CPU (TransformerModel, non-MLA branch) and as
        // CudaTransformerModel's _ropeDim — these must agree or the kernel would index a
        // differently-sized inverse-frequency vector.
        int ropeDim = rope.DimensionCount != 0 ? rope.DimensionCount : config.HeadDim;
        if (ropeDim == 0) ropeDim = config.HeadDim;
        if (ropeDim <= 0 || ropeDim % 2 != 0) return (0, 1.0f);

        int halfDim = ropeDim / 2;
        float[] invFreq = new float[halfDim];
        RoPE.ComputeYarnInverseFrequencies(
            ropeDim, rope.Theta, rope.ScalingFactor, rope.OrigMaxSeqLen,
            rope.BetaFast, rope.BetaSlow, invFreq);

        // AllocAndUpload is HOST-SYNCHRONOUS — it does not return until the source bytes have been
        // read — so the `fixed` pin covers the whole transfer and the managed array is free to move
        // again once the block exits. (A bare async copy here would be a use-after-unpin.) That
        // holds for the #509 pinned staging path too: it finishes its host-side memcpy out of this
        // array, and drains both DMA streams, before returning. This vector is also far below the
        // staging threshold, so in practice it takes the plain cuMemcpyHtoD_v2 anyway.
        long bytes = (long)halfDim * sizeof(float);
        nint devPtr;
        fixed (float* p = invFreq)
            devPtr = AllocAndUpload((nint)p, bytes, allocs);

        return (devPtr, rope.ComputeYarnMscaleMultiplier(config.Architecture));
    }

    /// <summary>Upload raw quantized weight bytes to GPU (no dequant). For decode quantized GEMV.</summary>
    private static nint UploadQuantized(nint hostPtr, QuantizationType qt,
                                          int outputDim, int inputDim, List<nint> allocs)
    {
        if (qt is QuantizationType.F16 or QuantizationType.F32)
            return 0; // Non-quantized weights don't need a separate quantized copy

        long quantBytes = Dequantize.RowByteSize(inputDim, qt) * outputDim;
        if (qt == QuantizationType.I2_S)
            quantBytes += 4; // include the trailing per-tensor float32 scale (RowByteSize excludes it).
                             // The I2_S GEMV/dequant kernels read the scale from the tensor tail at
                             // byte offset n·k/4, so the device copy must include these +4 bytes.
        nint devPtr = AllocWeight(quantBytes, "weight upload", allocs);
        MemcpyHtoDOrThrowWithContext(devPtr, hostPtr, quantBytes, "weight upload");
        return devPtr;
    }

    /// <summary>
    /// Allocates a model-lifetime weight buffer from the open <see cref="CudaWeightArena"/>, else with its own
    /// <c>cuMemAlloc</c> recorded in <paramref name="allocs"/>. Never for a buffer that is freed on its own.
    /// </summary>
    internal static nint AllocWeight(long bytes, string label, List<nint> allocs)
    {
        nint devPtr = CudaWeightArena.Current?.TryAlloc(bytes) ?? 0;
        if (devPtr != 0)
            return devPtr;
        AllocOrThrowWithContext(bytes, label, out devPtr);
        allocs.Add(devPtr);
        return devPtr;
    }

    /// <summary>
    /// Allocates a single packed device buffer and uploads three CPU quantized weight
    /// tensors directly into it via H2D copies at row offsets along the N (output)
    /// dimension. Returns the packed handle plus three sub-pointers (Q/K/V) that
    /// alias into the packed buffer — bit-identical to the layout of three separate
    /// per-tensor uploads, but stored ONCE. Returns all-zero on failure (caller falls
    /// back to per-tensor uploads).
    /// <para>
    /// Conditions for packing (must all hold):
    ///  - all three weights are quantized (skip F16/F32 — those don't get a quant copy)
    ///  - all three share the same quantization type
    ///  - that type has a loaded quantized-GEMV kernel (the only consumer of these pointers)
    ///  - the input dim (K) matches across all three
    /// </para>
    /// <para>
    /// VRAM saving vs. previous "separate + DtoD-pack" approach: eliminates the
    /// duplicate copy that held the three tensors a second time (~Q+K+V row-bytes
    /// per layer). Q4_K_M Qwen3-8B (k=4096, 36 layers): saves ~2.5 GB.
    /// </para>
    /// <para>
    /// Why this is safe: every consumer of <c>QQuant</c>/<c>KQuant</c>/<c>VQuant</c>
    /// (Project, ProjectGpu, MMQ GEMV) iterates exactly <c>outputDim</c> rows starting
    /// at the given pointer. Slicing into the packed buffer is invisible to the kernel
    /// — it sees the same row layout as a standalone per-tensor allocation.
    /// </para>
    /// </summary>
    /// <returns>Tuple of (packed handle, packed quant type, packed output dim,
    /// q-slice pointer, k-slice pointer, v-slice pointer). All zero on failure.</returns>
    private static (nint Packed, QuantizationType PackedQt, int PackedOut,
                    nint QSlice, nint KSlice, nint VSlice) TryUploadPackedThree(
        nint qHost, QuantizationType qQt, int qOut, int qIn,
        nint kHost, QuantizationType kQt, int kOut, int kIn,
        nint vHost, QuantizationType vQt, int vOut, int vIn,
        List<nint> allocs, CudaKernels kernels)
    {
        if (qQt is QuantizationType.F16 or QuantizationType.F32) return default;
        if (qQt != kQt || qQt != vQt) return default;
        if (!kernels.HasLoadedQuantizedGemv(qQt)) return default;
        if (qIn != kIn || qIn != vIn) return default;

        long rowBytes = Dequantize.RowByteSize(qIn, qQt);
        long qBytes = rowBytes * qOut;
        long kBytes = rowBytes * kOut;
        long vBytes = rowBytes * vOut;
        long totalBytes = qBytes + kBytes + vBytes;

        nint packed = AllocWeight(totalBytes, "QkvPacked", allocs);
        // Upload each tensor's bytes directly into its slice — no intermediate alloc,
        // no D2D copy. Slices are NOT in `allocs` (they alias `packed`).
        nint qSlice = packed;
        nint kSlice = packed + (nint)qBytes;
        nint vSlice = packed + (nint)(qBytes + kBytes);
        MemcpyHtoDOrThrowWithContext(qSlice, qHost, qBytes, "QkvPacked.Q");
        MemcpyHtoDOrThrowWithContext(kSlice, kHost, kBytes, "QkvPacked.K");
        MemcpyHtoDOrThrowWithContext(vSlice, vHost, vBytes, "QkvPacked.V");
        return (packed, qQt, qOut + kOut + vOut, qSlice, kSlice, vSlice);
    }

    /// <summary>
    /// Two-tensor variant of <see cref="TryUploadPackedThree"/>. Used to fuse
    /// Gate + Up MLP projections into a single decode-time GEMV with one
    /// shared quantized weight buffer.
    /// </summary>
    private static (nint Packed, QuantizationType PackedQt, int PackedOut,
                    nint ASlice, nint BSlice) TryUploadPackedTwo(
        nint aHost, QuantizationType aQt, int aOut, int aIn,
        nint bHost, QuantizationType bQt, int bOut, int bIn,
        List<nint> allocs, CudaKernels kernels)
    {
        if (aQt is QuantizationType.F16 or QuantizationType.F32) return default;
        if (aQt != bQt) return default;
        if (!kernels.HasLoadedQuantizedGemv(aQt)) return default;
        if (aIn != bIn) return default;

        long rowBytes = Dequantize.RowByteSize(aIn, aQt);
        long aBytes = rowBytes * aOut;
        long bBytes = rowBytes * bOut;
        long totalBytes = aBytes + bBytes;

        nint packed = AllocWeight(totalBytes, "GateUpPacked", allocs);
        nint aSlice = packed;
        nint bSlice = packed + (nint)aBytes;
        MemcpyHtoDOrThrowWithContext(aSlice, aHost, aBytes, "GateUpPacked.Gate");
        MemcpyHtoDOrThrowWithContext(bSlice, bHost, bBytes, "GateUpPacked.Up");
        return (packed, aQt, aOut + bOut, aSlice, bSlice);
    }

    /// <summary>Upload quantized weight to GPU, then dequantize to FP16 on device.</summary>
    private static nint UploadAndDequant(nint hostPtr, QuantizationType qt,
                                           int outputDim, int inputDim,
                                           List<nint> allocs, CudaKernels kernels, nint stream,
                                           string tensorLabel)
    {
        // 64-bit: `outputDim * inputDim` overflows int for a tensor of >2^31 elements
        // (e.g. a 256k-vocab x 16384-hidden LM head = 4.2e9). Every byte-size below already
        // widens to long; the element COUNT itself was the remaining 32-bit product.
        long totalElements = (long)outputDim * inputDim;

        if (qt == QuantizationType.F16)
        {
            // Already FP16 — just upload
            long bytes = (long)totalElements * sizeof(ushort);
            return AllocAndUpload(hostPtr, bytes, allocs);
        }

        if (qt == QuantizationType.F32)
        {
            // Upload F32, convert to F16 on device
            long f32Bytes = (long)totalElements * sizeof(float);
            nint devF32 = AllocAndUpload(hostPtr, f32Bytes, allocs);
            long f16Bytes = (long)totalElements * sizeof(ushort);
            CudaDriverApi.cuMemAlloc_v2(out nint devF16, (nuint)f16Bytes).ThrowOnError();
            allocs.Add(devF16);
            // The kernel API takes an int element count; fail loudly rather than
            // silently truncating a >2^31-element tensor.
            kernels.LaunchConvertF32ToF16(devF32, devF16, checked((int)totalElements), stream);
            CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
            allocs.Remove(devF32);
            CudaDriverApi.cuMemFree_v2(devF32);
            return devF16;
        }

        if (qt == QuantizationType.I2_S)
        {
            // I2_S (BitNet ternary): the per-tensor float32 scale lives at the tensor tail
            // (byte offset n·k/4), not per block — so the tail offset must be derived from
            // (outputDim, inputDim), which the generic element-count dequant API cannot do.
            // Upload the packed body + trailing scale (+4), then dequant via the I2_S kernel.
            long packedBytes = Dequantize.RowByteSize(inputDim, qt) * outputDim + 4;
            nint devI2s = AllocAndUpload(hostPtr, packedBytes, allocs);

            long i2sFp16Bytes = (long)totalElements * sizeof(ushort);
            CudaDriverApi.cuMemAlloc_v2(out nint devI2sFp16, (nuint)i2sFp16Bytes).ThrowOnError();
            allocs.Add(devI2sFp16);

            kernels.LaunchDequantI2_SToF16(devI2s, devI2sFp16, outputDim, inputDim, stream);
            return devI2sFp16;
        }

        // No dedicated handling above (no native GEMV/MMQ kernel for this type) — about to
        // fall back to a full, model-lifetime-resident dequant. Gated: see
        // CudaKernels.EnsureQuantExpansionAllowed for why this defaults to a hard failure.
        long quantBytes = Dequantize.RowByteSize(inputDim, qt) * outputDim;
        long fp16Bytes = (long)totalElements * sizeof(ushort);
        CudaKernels.EnsureQuantExpansionAllowed(qt, tensorLabel, quantBytes, fp16Bytes);

        // Quantized: upload raw bytes, dequant to FP16 on device
        nint devQuant = AllocAndUpload(hostPtr, quantBytes, allocs);

        CudaDriverApi.cuMemAlloc_v2(out nint devFp16, (nuint)fp16Bytes).ThrowOnError();
        allocs.Add(devFp16);

        kernels.LaunchDequantToF16(devQuant, qt, devFp16, checked((int)totalElements), stream);
        // Free the transient raw-quant upload once the dequant kernel has consumed it — it is
        // never read again (mirrors the F32 branch above, which already frees its own
        // transient upload the same way).
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
        allocs.Remove(devQuant);
        CudaDriverApi.cuMemFree_v2(devQuant);
        return devFp16;
    }

    /// <summary>Upload float[] norm weight → FP16 on device (F32→F16 conversion via GPU kernel).</summary>
    private static unsafe nint UploadNormWeight(float[] weight, List<nint> allocs,
                                                  CudaKernels kernels, nint stream)
    {
        int n = weight.Length;

        // Upload F32 to temp buffer, then convert to FP16 on device
        long f32Bytes = (long)n * sizeof(float);
        long f16Bytes = (long)n * sizeof(ushort);
        CudaDriverApi.cuMemAlloc_v2(out nint devF32, (nuint)f32Bytes).ThrowOnError();
        allocs.Add(devF32);
        fixed (float* ptr = weight)
            CudaDriverApi.cuMemcpyHtoD_v2(devF32, (nint)ptr, (nuint)f32Bytes).ThrowOnError();

        CudaDriverApi.cuMemAlloc_v2(out nint devF16, (nuint)f16Bytes).ThrowOnError();
        allocs.Add(devF16);
        kernels.LaunchConvertF32ToF16(devF32, devF16, n, stream);

        return devF16;
    }

    /// <summary>
    /// Upload a float[] to device as RAW F32 (no FP16 conversion) — for kernel parameters typed
    /// <c>const float*</c>, e.g. the gpt-oss attention sinks (#365). The allocation is appended to
    /// <paramref name="allocs"/> immediately after <c>cuMemAlloc_v2</c> (issue #383 ledger pattern)
    /// so a failure of the copy, or of any later step in the load, still unwinds this buffer.
    /// </summary>
    private static unsafe nint UploadF32Vector(float[] values, List<nint> allocs)
    {
        long bytes = (long)values.Length * sizeof(float);
        AllocOrThrowWithContext(bytes, "attention sinks upload", out nint devPtr);
        allocs.Add(devPtr);
        fixed (float* ptr = values)
            MemcpyHtoDOrThrowWithContext(devPtr, (nint)ptr, bytes, "attention sinks upload");
        return devPtr;
    }

    /// <summary>Upload optional float[] bias → FP16 on device. Returns 0 if bias is null.</summary>
    private static nint UploadBias(float[]? bias, List<nint> allocs,
                                     CudaKernels kernels, nint stream)
    {
        if (bias is null) return 0;
        return UploadNormWeight(bias, allocs, kernels, stream);
    }

    private static bool IsQuantized(QuantizationType qt) =>
        qt is not QuantizationType.F16 and not QuantizationType.F32;

    /// <summary>
    /// Whether to skip the persistent FP16 copy for this quant type.
    /// Only skip when we have BOTH a loaded custom quantized GEMV kernel (for decode)
    /// AND a dequant-to-F16 kernel (for on-the-fly prefill GEMM via scratch buffer).
    /// Types without a loaded custom GEMV keep persistent FP16
    /// because the scratch buffer approach requires cuBLAS fallback.
    /// </summary>
    private static bool SkipFp16(QuantizationType qt, CudaKernels kernels) =>
        kernels.HasLoadedQuantizedGemv(qt)
            || qt == QuantizationType.I2_S; // I2_S: decode GEMV + on-the-fly prefill dequant (LaunchDequantI2_SToF16)

    /// <summary>Allocate device memory and copy host data.</summary>
    private static nint AllocAndUpload(nint hostPtr, long bytes, List<nint> allocs)
    {
        AllocOrThrowWithContext(bytes, "weight upload", out nint devPtr);
        allocs.Add(devPtr);
        MemcpyHtoDOrThrowWithContext(devPtr, hostPtr, bytes, "weight upload");
        return devPtr;
    }

    /// <summary>
    /// Allocates device memory; on failure (typically OOM), augments the exception
    /// with VRAM context (free / total) and the requested size. Used by the packed
    /// weight allocators where running out of VRAM is the primary suspected failure.
    /// </summary>
    private static void AllocOrThrowWithContext(long bytes, string label, out nint devPtr)
    {
        int rc = CudaDriverApi.cuMemAlloc_v2(out devPtr, (nuint)bytes);
        if (rc == 0) return;
        // Best-effort mem probe for diagnostics; ignore probe failure.
        nuint free = 0, total = 0;
        _ = CudaDriverApi.cuMemGetInfo_v2(out free, out total);
        throw new InvalidOperationException(
            $"CUDA OOM allocating {label} ({bytes / (1024.0 * 1024.0):F1} MiB requested). " +
            $"Free VRAM: {free / (1024.0 * 1024.0):F1} MiB / {total / (1024.0 * 1024.0):F1} MiB total. " +
            $"Underlying cuMemAlloc rc={rc}.");
    }

    /// <summary>
    /// Host-synchronous H2D copy that augments OOM-class failures with VRAM context.
    /// CUDA can defer page commits until first write, so an alloc may succeed and
    /// the subsequent memcpy reports OOM.
    /// </summary>
    /// <remarks>
    /// Issue #509: when a <see cref="CudaWeightUploadStaging"/> scope is open on this thread and
    /// the transfer is larger than one staging chunk, the bytes go through the pinned,
    /// double-buffered chunk pair instead of a single pageable <c>cuMemcpyHtoD_v2</c>. The
    /// observable contract is unchanged — the call still does not return until the host source has
    /// been fully read and the device buffer fully written (see the staging class's remarks for
    /// the three callers that depend on exactly that). A staging failure to create its pinned pair
    /// degrades silently to the direct path; a staging failure mid-transfer falls through to the
    /// same diagnostic throw below.
    /// </remarks>
    private static void MemcpyHtoDOrThrowWithContext(nint devPtr, nint hostPtr, long bytes, string label)
    {
        var staging = CudaWeightUploadStaging.Current;
        int rc;
        if (staging is not null && staging.ShouldStage(bytes))
        {
            rc = staging.Upload(devPtr, hostPtr, bytes);
            if (rc == -1)
            {
                // Pinned pair unavailable on this host — fall back to the legacy path.
                rc = CudaDriverApi.cuMemcpyHtoD_v2(devPtr, hostPtr, (nuint)bytes);
                if (rc == 0) staging.RecordDirect(bytes);
            }
        }
        else
        {
            rc = CudaDriverApi.cuMemcpyHtoD_v2(devPtr, hostPtr, (nuint)bytes);
            if (rc == 0) staging?.RecordDirect(bytes);
        }
        if (rc == 0) return;
        nuint free = 0, total = 0;
        _ = CudaDriverApi.cuMemGetInfo_v2(out free, out total);
        throw new InvalidOperationException(
            $"CUDA H2D failure for {label} ({bytes / (1024.0 * 1024.0):F1} MiB). " +
            $"Free VRAM: {free / (1024.0 * 1024.0):F1} MiB / {total / (1024.0 * 1024.0):F1} MiB total. " +
            $"Underlying cuMemcpyHtoD rc={rc} (typically rc=2 → OOM via deferred page commit).");
    }

    public void Dispose()
    {
        foreach (nint ptr in _allAllocations)
        {
            if (ptr != 0)
                CudaDriverApi.cuMemFree_v2(ptr);
        }
        _allAllocations.Clear();
        _arena?.Dispose();
        _arena = null;
    }
}
