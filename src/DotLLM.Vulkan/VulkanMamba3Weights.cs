using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan;

/// <summary>
/// Per-layer weight buffers on a Vulkan device for the Mamba-3 model (SISO and MIMO).
/// Mirrors <see cref="VulkanNemotronHWeights"/>'s upload/lifetime pattern but with a
/// single per-layer projection bundle (the Mamba-3 mixer tensors) rather than the three
/// hybrid sub-bundles of NemotronH.
/// </summary>
/// <remarks>
/// <para>
/// <b>Two-mode storage.</b> The matmul-target projections (<c>in_proj</c>, <c>out_proj</c>,
/// <c>lm_head</c>) honour the optional Q8_0 overlay on <see cref="Mamba3Weights"/> /
/// <see cref="Mamba3LayerQuantOverlay"/>: when the overlay is set and the contraction axis
/// is a multiple of 32 (the Q8_0 group size) the raw Q8_0 blocks are uploaded verbatim and
/// the forward pass dispatches them through the existing
/// <see cref="DotLLM.Vulkan.Kernels.MatMulQ8_0Kernel"/> /
/// <see cref="DotLLM.Vulkan.Kernels.MatMulQ8_0GemmKernel"/> kernels, mirroring the standard
/// transformer at <see cref="VulkanWeights"/>. Otherwise — and on every production load
/// path today, since <see cref="Mamba3WeightLoader"/> emits only F32 handles — the F32
/// source is uploaded verbatim and the forward pass uses <c>matmul_f32</c>.
/// </para>
/// <para>
/// <b>Token embedding.</b> Always uploaded as F32 regardless of any overlay — the
/// embedding gather uses <c>vkCmdCopyBuffer</c> with row-major byte offsets, which only
/// works with a contiguous F32 layout. Same convention as <see cref="VulkanWeights"/> and
/// <see cref="VulkanNemotronHWeights"/>.
/// </para>
/// <para>
/// <b>Small per-layer tensors.</b> Norms (<c>Norm</c>, <c>BNorm</c>, <c>CNorm</c>,
/// <c>FinalNorm</c>), biases (<c>BBias</c>, <c>CBias</c>, <c>DtBias</c>), per-head decay
/// (<c>D</c>), and the MIMO per-rank weights (<c>mimo_z</c>, <c>mimo_o</c>) are always
/// F32. They are never quantised in production GGUFs (and the overlay schema does not
/// expose Q8_0 slots for them).
/// </para>
/// <para>
/// <b>SISO and MIMO.</b> Both checkpoint flavours land here. SISO uploads the canonical
/// 9 per-layer mixer tensors; MIMO additionally uploads the per-rank gate / output
/// contraction weights (<c>mimo_z</c>, <c>mimo_o</c>) and lays <c>B_bias</c>/<c>C_bias</c>
/// out as the rank-expanded <c>[num_heads, mimo_rank, state_size]</c> form the canonical
/// MIMO scan expects. The canonical kernel folds <c>mimo_x</c> (V's per-rank expansion)
/// into the rank-summed K·V state update inside <c>ExecuteMimo</c>, so the Vulkan side
/// does not consume <c>mimo_x</c> directly — it lives on the CPU loader for compatibility
/// with canonical checkpoints but is not uploaded.
/// </para>
/// </remarks>
internal sealed class VulkanMamba3Weights : IDisposable
{
    /// <summary>Host-readable base tables for the model-site DoRA <c>g</c> (#2333 phase 2): the embedding table and the LM-head weight, kept alive by the loaded model's mapping.</summary>
    internal ModelSiteTable? SiteEmbedTable { get; set; }

    /// <inheritdoc cref="SiteEmbedTable"/>
    internal ModelSiteTable? SiteHeadTable { get; set; }

    /// <summary>Per-layer Mamba-3 mixer weight buffers (SISO).</summary>
    /// <remarks>
    /// <para>
    /// Holds device-local buffers for every projection plus tiny host-side mirrors
    /// (<see cref="BNormHost"/>, <see cref="CNormHost"/>, <see cref="BBiasHost"/>,
    /// <see cref="CBiasHost"/>, <see cref="DtBiasHost"/>) for the four small tensors
    /// the per-token CPU preprocessing block reads. Keeping these as managed
    /// <c>float[]</c> mirrors saves a per-layer device-local-buffer download path
    /// during the host prep step.
    /// </para>
    /// </remarks>
    internal sealed class LayerBuffers : IDisposable
    {
        public required VulkanDevice.Buffer Norm { get; init; }
        public required VulkanDevice.Buffer InProj { get; init; }
        public required VulkanDevice.Buffer OutProj { get; init; }
        public required VulkanDevice.Buffer BNorm { get; init; }
        public required VulkanDevice.Buffer CNorm { get; init; }
        public required VulkanDevice.Buffer BBias { get; init; }
        public required VulkanDevice.Buffer CBias { get; init; }
        public required VulkanDevice.Buffer D { get; init; }
        public required VulkanDevice.Buffer DtBias { get; init; }

        // MIMO-only per-rank weights (null on a SISO layer). The MIMO scan kernel needs
        // both bound when nRank > 1 — the canonical kernel folds mimo_x into the rank-
        // summed state update, so it is intentionally NOT mirrored on the device.
        public VulkanDevice.Buffer? MimoZ { get; init; }
        public VulkanDevice.Buffer? MimoO { get; init; }

        public required int InProjOutputDim { get; init; }
        public required int InProjInputDim { get; init; }
        public required int OutProjOutputDim { get; init; }
        public required int OutProjInputDim { get; init; }

        // Device-side storage type per matmul-target projection. <see cref="QuantizationType.Q8_0"/>
        // when the source carried a Q8_0 overlay AND the contraction axis is a multiple of 32;
        // <see cref="QuantizationType.F32"/> otherwise. The forward pass branches on this to
        // choose the matmul kernel (<c>matmul_q8_0[_gemm]</c> vs <c>matmul_f32</c>) — same
        // routing as <see cref="VulkanNemotronHTransformerModel"/>.
        public QuantizationType InProjDeviceQuantType { get; init; }
        public QuantizationType OutProjDeviceQuantType { get; init; }

        // Host-side mirrors of the tiny tensors consumed by the per-token CPU prep.
        // BBiasHost / CBiasHost are sized to nHead * effectiveRank * dState — for SISO
        // that is nHead * dState; for MIMO it is nHead * mimoRank * dState laid out
        // [H, R, N] row-major (matches Mamba3Block.ForwardMimo's bias indexing).
        public required float[] BNormHost { get; init; }
        public required float[] CNormHost { get; init; }
        public required float[] BBiasHost { get; init; }
        public required float[] CBiasHost { get; init; }
        public required float[] DtBiasHost { get; init; }

        public void Dispose()
        {
            Norm.Dispose();
            InProj.Dispose();
            OutProj.Dispose();
            BNorm.Dispose();
            CNorm.Dispose();
            BBias.Dispose();
            CBias.Dispose();
            D.Dispose();
            DtBias.Dispose();
            MimoZ?.Dispose();
            MimoO?.Dispose();
        }
    }

    private readonly LayerBuffers[] _layers;

    public LayerBuffers[] Layers => _layers;

    public VulkanDevice.Buffer TokenEmbedding { get; }
    public int VocabSize { get; }
    public int HiddenSize { get; }

    public VulkanDevice.Buffer FinalNormWeight { get; }
    public VulkanDevice.Buffer LmHead { get; }
    public int LmHeadOutputDim { get; }
    public int LmHeadInputDim { get; }

    /// <summary>Device-side storage type for <see cref="LmHead"/>. <see cref="QuantizationType.Q8_0"/>
    /// when the source carried a Q8_0 overlay AND <c>hidden_size % 32 == 0</c>;
    /// <see cref="QuantizationType.F32"/> otherwise.</summary>
    public QuantizationType LmHeadDeviceQuantType { get; }

    public long AllocatedBytes { get; }

    private VulkanMamba3Weights(
        LayerBuffers[] layers,
        VulkanDevice.Buffer tokenEmbedding, int vocabSize, int hiddenSize,
        VulkanDevice.Buffer finalNorm,
        VulkanDevice.Buffer lmHead, QuantizationType lmHeadDeviceQt,
        int lmHeadOutputDim, int lmHeadInputDim,
        long allocatedBytes)
    {
        _layers = layers;
        TokenEmbedding = tokenEmbedding;
        VocabSize = vocabSize;
        HiddenSize = hiddenSize;
        FinalNormWeight = finalNorm;
        LmHead = lmHead;
        LmHeadDeviceQuantType = lmHeadDeviceQt;
        LmHeadOutputDim = lmHeadOutputDim;
        LmHeadInputDim = lmHeadInputDim;
        AllocatedBytes = allocatedBytes;
    }

    /// <summary>
    /// Uploads a Mamba-3 model's weights (SISO or MIMO) to the Vulkan device. Every F32
    /// tensor handle in <paramref name="weights"/> must be populated —
    /// <see cref="Mamba3WeightLoader"/> already enforces F32 at load time. The optional
    /// Q8_0 overlay (<see cref="Mamba3Weights.LmHeadQ8Ptr"/> et al.) is honoured for the
    /// matmul-target projections when the contraction axis is a multiple of 32; the F32
    /// handle is still required (the CPU oracle reads it) but is not uploaded when the
    /// overlay is consumed.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The supplied <paramref name="config"/> requests a non-positive MIMO rank.
    /// </exception>
    public static VulkanMamba3Weights Upload(
        VulkanDevice device, ModelConfig config, Mamba3Weights weights)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);

        Mamba3Config m3 = config.Mamba3Config
            ?? throw new ArgumentException(
                "ModelConfig.Mamba3Config must be populated for VulkanMamba3Weights.",
                nameof(config));

        bool isMimo = m3.IsMimo;
        int mimoRank = isMimo ? m3.MimoRank : 1;
        if (mimoRank < 1)
            throw new ArgumentException(
                $"Mamba3Config.MimoRank must be >= 1 (got {mimoRank}).", nameof(config));

        if (weights.Report.HasMissingRequired)
            throw new InvalidDataException(
                $"Mamba-3 weights are incomplete ({weights.Report.MissingRequiredCount} required tensors missing).");

        int numLayers = config.NumLayers;
        int hidden = config.HiddenSize;
        int vocab = config.VocabSize;
        int dInner = m3.DInner;
        int dState = m3.StateSize;
        int nHead = m3.NumHeads;
        int headDim = m3.HeadDim;
        int dInProj = m3.InputProjectionDim;

        // Per-layer rank-aware bias element count. SISO: H * 1 * N == H * N. MIMO:
        // H * R * N (canonical [H, R, N] layout, validated by the loader).
        int bcBiasElems = nHead * mimoRank * dState;
        // mimo_z / mimo_o per-layer element count when MIMO is on.
        int mimoElems = nHead * mimoRank * headDim;

        // Largest single matrix we will upload, in its F32 form. Used to size the
        // staging buffer once and reuse it across every device-local copy.
        long maxBytes = ComputeMaxStagingBytes(
            numLayers, hidden, vocab, dInner, dState, nHead, dInProj, bcBiasElems, mimoElems);
        VulkanWeightImportPolicy.Reset();
        using var staging = VulkanStagingBuffer.Create(device, maxBytes);

        long totalBytes = 0;

        // Token embedding [vocab, hidden]. Always F32 — the embedding gather uses
        // byte-offset vkCmdCopyBuffer which needs a contiguous F32 layout. Same convention
        // as VulkanWeights / VulkanNemotronHWeights.
        var tokenEmbed = UploadTensor(device, staging, weights.TokenEmbedding, (long)vocab * hidden, out long tokenBytes);
        totalBytes += tokenBytes;

        // Final norm [hidden].
        var finalNorm = UploadTensor(device, staging, weights.FinalNorm, hidden, out long fnBytes);
        totalBytes += fnBytes;

        // LM head [vocab, hidden]. Whether tied or not, the weight loader gives us a
        // populated handle; we always upload a separate device buffer so the model doesn't
        // need to know about tying. Honours the quant overlay (Q8_0 / Q4_K / Q5_K /
        // Q6_K — Phase 1 of the K-quant work) when present and the contraction axis
        // (hidden) is aligned to the format's group size; otherwise falls back to the
        // F32 source upload.
        bool lmKeepQuant = KeepQuantOnDevice(weights.LmHeadQuantTypeOverlay, hidden) && weights.LmHeadQ8Ptr != 0;
        VulkanDevice.Buffer lmHead;
        QuantizationType lmHeadDeviceQt;
        long lmBytes;
        if (lmKeepQuant)
        {
            lmBytes = Dequantize.RowByteSize(hidden, weights.LmHeadQuantTypeOverlay) * vocab;
            lmHead = AllocateRawBytes(device, staging, weights.LmHeadQ8Ptr, lmBytes);
            lmHeadDeviceQt = weights.LmHeadQuantTypeOverlay;
        }
        else
        {
            lmHead = UploadTensor(device, staging, weights.LmHead, (long)vocab * hidden, out lmBytes);
            lmHeadDeviceQt = QuantizationType.F32;
        }
        totalBytes += lmBytes;

        // Per-layer overlays — null on production load paths (production loaders never set
        // them); tests populate one entry per layer to drive the Q8_0 matmul kernels.
        Mamba3LayerQuantOverlay[]? overlays = weights.LayerOverlays;
        if (overlays is not null && overlays.Length != numLayers)
            throw new ArgumentException(
                $"Mamba3Weights.LayerOverlays length {overlays.Length} != NumLayers {numLayers}.",
                nameof(weights));

        var layers = new LayerBuffers[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            ref readonly var lw = ref weights.Layers[i];
            Mamba3LayerQuantOverlay? layerOv = overlays?[i];

            var norm = UploadTensor(device, staging, lw.Norm, hidden, out long normBytes);

            // in_proj: contraction axis = hiddenSize. Honours the quant overlay (Q8_0 /
            // Q4_K / Q5_K / Q6_K — Phase 1 of K-quant work) when set AND hidden is
            // aligned to the format's group size; otherwise falls back to F32 source
            // upload.
            VulkanDevice.Buffer inProj;
            QuantizationType inProjDeviceQt;
            long inProjBytes;
            bool inProjKeepQuant = layerOv is not null
                && KeepQuantOnDevice(layerOv.InProjQuantTypeOverlay, hidden)
                && layerOv.InProjQ8Ptr != 0;
            if (inProjKeepQuant)
            {
                inProjBytes = Dequantize.RowByteSize(hidden, layerOv!.InProjQuantTypeOverlay) * dInProj;
                inProj = AllocateRawBytes(device, staging, layerOv.InProjQ8Ptr, inProjBytes);
                inProjDeviceQt = layerOv.InProjQuantTypeOverlay;
            }
            else
            {
                inProj = UploadTensor(device, staging, lw.InProj, (long)dInProj * hidden, out inProjBytes);
                inProjDeviceQt = QuantizationType.F32;
            }

            // out_proj: contraction axis = dInner. Honours the quant overlay when set
            // AND dInner is aligned to the format's group size.
            VulkanDevice.Buffer outProj;
            QuantizationType outProjDeviceQt;
            long outProjBytes;
            bool outProjKeepQuant = layerOv is not null
                && KeepQuantOnDevice(layerOv.OutProjQuantTypeOverlay, dInner)
                && layerOv.OutProjQ8Ptr != 0;
            if (outProjKeepQuant)
            {
                outProjBytes = Dequantize.RowByteSize(dInner, layerOv!.OutProjQuantTypeOverlay) * hidden;
                outProj = AllocateRawBytes(device, staging, layerOv.OutProjQ8Ptr, outProjBytes);
                outProjDeviceQt = layerOv.OutProjQuantTypeOverlay;
            }
            else
            {
                outProj = UploadTensor(device, staging, lw.OutProj, (long)hidden * dInner, out outProjBytes);
                outProjDeviceQt = QuantizationType.F32;
            }
            var bNorm = UploadTensor(device, staging, lw.BNorm, dState, out long bNormBytes);
            var cNorm = UploadTensor(device, staging, lw.CNorm, dState, out long cNormBytes);
            // Bias shape on disk: SISO [n_head, 1, d_state] (element count H·N), MIMO
            // [n_head, mimo_rank, d_state] (element count H·R·N). Element count is the
            // only thing the upload path cares about — the rank-expanded slot ordering
            // is preserved verbatim by the row-major copy.
            var bBias = UploadTensor(device, staging, lw.BBias, bcBiasElems, out long bBiasBytes);
            var cBias = UploadTensor(device, staging, lw.CBias, bcBiasElems, out long cBiasBytes);
            var d = UploadTensor(device, staging, lw.D, nHead, out long dBytes);
            var dtBias = UploadTensor(device, staging, lw.DtBias, nHead, out long dtBytes);

            totalBytes += normBytes + inProjBytes + outProjBytes + bNormBytes + cNormBytes
                        + bBiasBytes + cBiasBytes + dBytes + dtBytes;

            VulkanDevice.Buffer? mimoZ = null;
            VulkanDevice.Buffer? mimoO = null;
            if (isMimo)
            {
                mimoZ = UploadTensor(device, staging, lw.MimoZ, mimoElems, out long mzBytes);
                mimoO = UploadTensor(device, staging, lw.MimoO, mimoElems, out long moBytes);
                totalBytes += mzBytes + moBytes;
                // mimo_x is intentionally not uploaded — the canonical MIMO scan folds
                // its V-rank expansion into the rank-summed K·V state update inside
                // ExecuteMimo (mirrored by Mamba3CanonicalSsdMimoF32Kernel).
            }

            var lb = new LayerBuffers
            {
                Norm = norm,
                InProj = inProj, InProjOutputDim = dInProj, InProjInputDim = hidden,
                InProjDeviceQuantType = inProjDeviceQt,
                OutProj = outProj, OutProjOutputDim = hidden, OutProjInputDim = dInner,
                OutProjDeviceQuantType = outProjDeviceQt,
                BNorm = bNorm, CNorm = cNorm,
                BBias = bBias, CBias = cBias,
                D = d, DtBias = dtBias,
                MimoZ = mimoZ, MimoO = mimoO,
                // Host-side mirrors of the small tensors the per-token CPU prep reads.
                BNormHost = SnapshotHost(lw.BNorm, dState),
                CNormHost = SnapshotHost(lw.CNorm, dState),
                BBiasHost = SnapshotHost(lw.BBias, bcBiasElems),
                CBiasHost = SnapshotHost(lw.CBias, bcBiasElems),
                DtBiasHost = SnapshotHost(lw.DtBias, nHead),
            };
            layers[i] = lb;
        }

        return new VulkanMamba3Weights(layers,
            tokenEmbed, vocab, hidden,
            finalNorm,
            lmHead, lmHeadDeviceQt, lmHeadOutputDim: vocab, lmHeadInputDim: hidden,
            totalBytes);
    }

    /// <summary>True iff a Q8_0 overlay can be kept on device as raw Q8_0 blocks — gated
    /// on the contraction dim being a multiple of the Q8_0 group size (32). When the
    /// constraint fails the upload silently falls back to the F32 source instead.</summary>
    private static bool KeepQ8OnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.Q8_0 && (contractionDim % 32) == 0;

    /// <summary>True iff a Q2_K overlay can be kept on device as raw Q2_K super-blocks
    /// — gated on the contraction dim being a multiple of 256.</summary>
    private static bool KeepQ2KOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.Q2_K && (contractionDim % 256) == 0;

    /// <summary>True iff a Q3_K overlay can be kept on device as raw Q3_K super-blocks
    /// — gated on the contraction dim being a multiple of 256.</summary>
    private static bool KeepQ3KOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.Q3_K && (contractionDim % 256) == 0;

    /// <summary>True iff a Q4_K overlay can be kept on device as raw Q4_K super-blocks
    /// — gated on the contraction dim being a multiple of the Q4_K super-block size
    /// (256). Phase 1 of K-quant work.</summary>
    private static bool KeepQ4KOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.Q4_K && (contractionDim % 256) == 0;

    /// <summary>True iff a Q5_K overlay can be kept on device as raw Q5_K super-blocks
    /// — gated on the contraction dim being a multiple of the Q5_K super-block size
    /// (256). Phase 1 sibling of <see cref="KeepQ4KOnDevice"/>.</summary>
    private static bool KeepQ5KOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.Q5_K && (contractionDim % 256) == 0;

    /// <summary>True iff a Q6_K overlay can be kept on device as raw Q6_K super-blocks
    /// — gated on the contraction dim being a multiple of the Q6_K super-block size
    /// (256). Phase 1 sibling of <see cref="KeepQ4KOnDevice"/> completing the K-quant
    /// matmul kernel coverage (Q4_K / Q5_K / Q6_K).</summary>
    private static bool KeepQ6KOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.Q6_K && (contractionDim % 256) == 0;

    /// <summary>True iff an IQ4_NL overlay can be kept on device as raw 18-byte blocks
    /// — gated on the contraction dim being a multiple of 32.</summary>
    private static bool KeepIq4NlOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.IQ4_NL && (contractionDim % 32) == 0;

    /// <summary>True iff an IQ4_XS overlay can be kept on device as raw 136-byte
    /// super-blocks — gated on the contraction dim being a multiple of 256.</summary>
    private static bool KeepIq4XsOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.IQ4_XS && (contractionDim % 256) == 0;
    /// <summary>True iff an IQ2_XXS overlay can be kept on device.</summary>
    private static bool KeepIq2XxsOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.IQ2_XXS && (contractionDim % 256) == 0;

    /// <summary>True iff an IQ2_XS overlay can be kept on device.</summary>
    private static bool KeepIq2XsOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.IQ2_XS && (contractionDim % 256) == 0;

    /// <summary>True iff an IQ2_S overlay can be kept on device. Also covers MOSTLY_IQ2_M.</summary>
    private static bool KeepIq2SOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.IQ2_S && (contractionDim % 256) == 0;

    /// <summary>True iff an IQ3_XXS overlay can be kept on device as raw 98-byte
    /// super-blocks — gated on the contraction dim being a multiple of 256.</summary>
    private static bool KeepIq3XxsOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.IQ3_XXS && (contractionDim % 256) == 0;

    /// <summary>True iff an IQ3_S overlay can be kept on device as raw 110-byte
    /// super-blocks — gated on the contraction dim being a multiple of 256.</summary>
    private static bool KeepIq3SOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.IQ3_S && (contractionDim % 256) == 0;

    /// <summary>True iff an IQ1_S overlay can be kept on device as raw 50-byte
    /// super-blocks — gated on the contraction dim being a multiple of 256.</summary>
    private static bool KeepIq1SOnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.IQ1_S && (contractionDim % 256) == 0;

    /// <summary>True iff an F16 overlay can be kept on device as raw 2-byte F16 elements
    /// — gated on the contraction dim being a multiple of 2. Phase 8 of the native
    /// matmul work — unblocks BF16 / F16 SafeTensors loads that previously had to expand
    /// to F32 at upload.</summary>
    private static bool KeepF16OnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.F16 && (contractionDim & 1) == 0;

    /// <summary>True iff a BF16 overlay can be kept on device as raw 2-byte BF16 elements
    /// — gated on the contraction dim being a multiple of 2. Phase 8 sibling of
    /// <see cref="KeepF16OnDevice"/>.</summary>
    private static bool KeepBf16OnDevice(QuantizationType qt, int contractionDim)
        => qt == QuantizationType.BF16 && (contractionDim & 1) == 0;

    /// <summary>True iff the overlay declares a supported on-device dtype (Q8_0, the
    /// K-quants Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, the IQ family IQ1_S/IQ2_*/IQ3_*/IQ4_*, F16 or
    /// BF16) AND the contraction axis is aligned to that format's group size. The
    /// disjunction below is the authority; keep this list in step with it. Narrower than the
    /// dense path's <c>VulkanWeights.DeviceQuantTypeFor</c>, which also keeps Q5_0, I2_S and
    /// PQ2_0.</summary>
    private static bool KeepQuantOnDevice(QuantizationType qt, int contractionDim)
        => KeepQ8OnDevice(qt, contractionDim)
        || KeepQ2KOnDevice(qt, contractionDim)
        || KeepQ3KOnDevice(qt, contractionDim)
        || KeepQ4KOnDevice(qt, contractionDim)
        || KeepQ5KOnDevice(qt, contractionDim)
        || KeepQ6KOnDevice(qt, contractionDim)
        || KeepIq4NlOnDevice(qt, contractionDim)
        || KeepIq4XsOnDevice(qt, contractionDim)
        || KeepIq2XxsOnDevice(qt, contractionDim)
        || KeepIq2XsOnDevice(qt, contractionDim)
        || KeepIq2SOnDevice(qt, contractionDim)
        || KeepIq3XxsOnDevice(qt, contractionDim)
        || KeepIq3SOnDevice(qt, contractionDim)
        || KeepIq1SOnDevice(qt, contractionDim)
        || KeepF16OnDevice(qt, contractionDim)
        || KeepBf16OnDevice(qt, contractionDim);

    /// <summary>Makes <paramref name="bytes"/> raw quant-block bytes at
    /// <paramref name="srcPtr"/> visible to the device. Same on-device byte layout as
    /// <see cref="VulkanWeights"/> so the existing <c>matmul_q8_0</c> /
    /// <c>matmul_q8_0_gemm</c> kernels can read it directly.
    /// <para>
    /// #508: the device image is the source bytes verbatim, so the mapped pages are
    /// aliased through <see cref="VulkanWeightImportPolicy"/> when the device accepts it
    /// (a UMA APU) and copied through <paramref name="staging"/> into a fresh
    /// device-local allocation otherwise.
    /// </para></summary>
    private static VulkanDevice.Buffer AllocateRawBytes(
        VulkanDevice device, VulkanStagingBuffer staging, nint srcPtr, long bytes)
    {
        // Deliberately NOT an import site. These pointers come from the optional Q8_0 /
        // K-quant overlay on Mamba3Weights, which production safetensors loaders never
        // attach — only mixed-quant test configs do, and those own the buffer themselves
        // with no contract that it outlives the Vulkan model. An import would alias it
        // for the model's lifetime. Staging keeps the copy semantics the overlay assumes.
        VulkanWeightImportPolicy.NoteStaged(srcPtr, bytes, "not_lifetime_owned");

        var dst = device.AllocateDeviceLocal(bytes);
        try
        {
            staging.UploadBytes(srcPtr, bytes, dst);
        }
        catch
        {
            dst.Dispose();
            throw;
        }
        return dst;
    }

    private static long ComputeMaxStagingBytes(
        int numLayers, int hidden, int vocab, int dInner, int dState, int nHead, int dInProj,
        int bcBiasElems, int mimoElems)
    {
        long max = 0;
        max = Math.Max(max, (long)vocab * hidden * sizeof(float));            // token embed / lm_head
        max = Math.Max(max, (long)dInProj * hidden * sizeof(float));          // in_proj
        max = Math.Max(max, (long)hidden * dInner * sizeof(float));           // out_proj
        max = Math.Max(max, (long)bcBiasElems * sizeof(float));               // B_bias / C_bias (rank-aware)
        max = Math.Max(max, (long)hidden * sizeof(float));                    // norms
        max = Math.Max(max, (long)dState * sizeof(float));                    // bc_norm
        max = Math.Max(max, (long)nHead * sizeof(float));                     // d, dt_bias
        max = Math.Max(max, (long)mimoElems * sizeof(float));                 // mimo_z / mimo_o
        return Math.Max(max, 64);
    }

    /// <summary>
    /// Copies the F32 tensor pointed to by <paramref name="handle"/> into a fresh managed
    /// array of length <paramref name="elements"/>. Used for the tiny host-side mirrors of
    /// per-layer tensors that the per-token CPU preprocessing block consumes.
    /// </summary>
    private static unsafe float[] SnapshotHost(Mamba3TensorHandle handle, int elements)
    {
        if (!handle.IsPopulated)
            throw new InvalidOperationException("Mamba-3 tensor handle is not populated.");
        if (handle.SourceDType != SafetensorsDType.F32)
            throw new NotSupportedException(
                $"Mamba-3 tensor dtype {handle.SourceDType} is not yet supported (expected F32).");
        var copy = new float[elements];
        new ReadOnlySpan<float>((void*)handle.Pointer, elements).CopyTo(copy);
        return copy;
    }

    private static unsafe VulkanDevice.Buffer UploadTensor(
        VulkanDevice device, VulkanStagingBuffer staging,
        Mamba3TensorHandle handle, long expectedElements, out long uploadedBytes)
    {
        if (!handle.IsPopulated)
            throw new InvalidOperationException(
                "Mamba-3 tensor handle is not populated — check Mamba3Weights.Report.");
        if (handle.SourceDType != SafetensorsDType.F32)
            throw new NotSupportedException(
                $"Mamba-3 tensor dtype {handle.SourceDType} is not yet supported (expected F32).");

        long bytes = expectedElements * sizeof(float);
        uploadedBytes = bytes;

        // #508: an F32 safetensors tensor goes to the device byte-for-byte, so the mapped
        // pages can be aliased rather than copied — but ONLY when the handle points into
        // the caller's mmap (OwnsMemory == false). An OwnsMemory == true handle is a
        // conversion buffer that Mamba3Weights.Dispose frees, and BuildOnDevice's contract
        // explicitly leaves that disposal to the caller, who may do it the moment the
        // model is built. Aliasing it would be a use-after-free on the GPU.
        if (!handle.OwnsMemory
            && VulkanWeightImportPolicy.TryImport(device, handle.Pointer, bytes, out var imported))
            return imported!;

        var buf = device.AllocateDeviceLocal(bytes);
        try
        {
            staging.UploadBytes(handle.Pointer, bytes, buf);
            VulkanWeightImportPolicy.NoteStaged(
                handle.Pointer, bytes, handle.OwnsMemory ? "not_lifetime_owned" : null);
        }
        catch
        {
            buf.Dispose();
            throw;
        }
        return buf;
    }

    public void Dispose()
    {
        TokenEmbedding.Dispose();
        FinalNormWeight.Dispose();
        LmHead.Dispose();
        for (int i = 0; i < _layers.Length; i++)
            _layers[i].Dispose();
    }
}
