using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Vulkan qwen4exp speculative decoding (issue #820, stage 2): the MTP draft head, per-row recurrent-state snapshots for the verify forward
/// and the (2..8-row) verify path. Mirrors the CPU oracle <c>Qwen4ExpTransformerModel</c> (<c>Qwen4ExpTransformerModel.Mtp.cs</c>).
/// </summary>
/// <remarks>
/// <para><b>Head.</b> One QSA + 512-expert MoE block on the 4-stream gated residual (<c>blk.48.*</c> of the separate <c>mtp-*.gguf</c>), fed by
/// the trunk's residual of the previous position and the next token: <c>R' = eh_proj([enorm(embed(t)) ; hnorm(R_s)])</c> per stream, GR-read,
/// QSA over the head's own dense K/V cells, GR-write, GR-read, MoE, GR-write, head mixer, the trunk's LM head. The block runs on a one-layer
/// <see cref="VulkanQwen3MoeHybridTransformerModel"/> (same kernels, own scratch, own K/V), the residual plumbing on this class's.
/// <c>eh_proj</c> is split once at load into its embedding and hidden halves (row-wise block copies of the Q8_0 matrix) so the front needs two
/// plain matmuls and one add instead of a concatenation (the Edge0 head, which ships the halves as <c>fc_embedding</c> / <c>fc_hidden</c>, uploads them in place).</para>
/// <para><b>Exactness.</b> Every emitted token is the verify row's argmax (the decoder accepts a draft only when it equals it), so the output is
/// the verify path's greedy, never a draft's. On Vulkan the multi-row kernels are not bit-identical to the 1-row decode (KL 2e-3..1.4e-2,
/// top-1 identical in the #876 measurements), so a near-tie can resolve differently from plain decode; that rate is measured, not assumed.</para>
/// </remarks>
public sealed unsafe partial class VulkanQwen4ExpTransformerModel : IEdge0MtpHeadAttachable
{
    /// <summary>Cells the head processes per command buffer when absorbing a trunk batch (bounds the head core's scratch).</summary>
    internal const int AbsorbChunk = 64;

    private string? _spvDir;
    private MtpHead? _mtp;

    // row snapshots
    private GdnScanMultiTokenSnapshotF32Kernel? _snapKernel;
    private Q4GdnRowSnapshots? _snapGdn;
    private int _snapCapacity;
    /// <summary>BENCH ONLY: true runs the pre-#2291 per-row F32 state snapshots (same process A/B arm).</summary>
    internal static bool LegacySnapshots { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_LEGACY_SNAP") == "1";
    private Q4GdnReplayRecord? _replay;   // #2291: the read-only verify's record (scan inputs + conv rows), not a copy of the state
    private bool _snapValid;
    private int _snapBase, _snapRowsRecorded;

    private float[]? _mtpLogits;

    /// <summary>
    /// Edge0 draft steps score only the pack's draft vocabulary (<c>draft_vocab.bin</c>, the LM head's Q8_0 rows read in place) instead of the
    /// full vocabulary (#2013). Verify is unchanged, so the text cannot change; only the drafts do. OPT-IN (<c>DOTLLM_EDGE0_DRAFT_VOCAB=1</c> at startup, or setting this): measured net slower, because the subset costs more acceptance than the cheaper LM head saves (see docs/SPECULATIVE.md).
    /// Applies to the arg-max draft path; <see cref="ForwardMtp"/> always returns the full logit row.
    /// </summary>
    public static bool Edge0DraftVocabEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_EDGE0_DRAFT_VOCAB") == "1";

    /// <summary>Diagnostic (#2013): also score the full vocabulary on every subset step and count agreement; off by default (costs a full LM-head GEMV per step).</summary>
    internal static bool DraftVocabAudit { get; set; }

    /// <summary>Audit counters: steps, same token, full argmax outside the subset (unreachable by the subset), full argmax inside yet different (must be 0 except exact ties).</summary>
    internal long AuditSteps, AuditAgree, AuditFullTopOutsideSubset, AuditDisagreeInside;

    /// <summary>Test / proof hook: draft steps that scored the vocabulary subset.</summary>
    internal long SubsetDraftSteps;

    /// <summary>Whether an Edge0 draft-vocab subset is attached (regardless of <see cref="Edge0DraftVocabEnabled"/>).</summary>
    internal bool HasDraftVocabSubset => _mtp?.DraftVocab is not null;

    /// <summary>Env var selecting the MTP <c>hnorm</c> convention: <c>stream</c> (default) or <c>joint</c> (same as the CPU oracle).</summary>
    public const string HnormEnvVar = Qwen4ExpTransformerModel.HnormEnvVar;

    /// <summary>True (default): <c>pre_fc_norm_hidden</c> normalises each residual stream on its own; false: one RMS over all streams.</summary>
    public bool MtpHnormPerStream { get; set; } = Environment.GetEnvironmentVariable(HnormEnvVar) != "joint";

    /// <summary>Path-proof counters (tests): draft steps, absorbed cells, verify forwards that recorded snapshots, restores.</summary>
    internal long DraftSteps, AbsorbedCells, SnapshotForwards, SnapshotRestores;

    /// <summary>Diagnostic: cumulative wall ms spent in the post-forward absorb, in snapshot restores and in draft steps (reset with <see cref="ResetMtpTimings"/>).</summary>
    public (double AbsorbMs, double RestoreMs, double DraftMs, long DraftSteps) MtpTimings
        => (_absorbTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency, _restoreTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency,
            _draftTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency, DraftSteps);

    /// <summary>Zeroes <see cref="MtpTimings"/>.</summary>
    public void ResetMtpTimings() { _absorbTicks = _restoreTicks = _draftTicks = _dRecTicks = _dSubTicks = _dDlTicks = _dPfTicks = 0; DraftSteps = 0; }

    private long _absorbTicks, _restoreTicks, _draftTicks;
    private long _dRecTicks, _dSubTicks, _dDlTicks, _dPfTicks;

    /// <summary>Diagnostic split of the cumulative draft-step wall time: command recording, submit + wait, logits download + host argmax, n-gram prefetch (ms; reset with <see cref="ResetMtpTimings"/>).</summary>
    public (double RecordMs, double SubmitMs, double DownloadMs, double PrefetchMs) DraftSplitMs
        => (_dRecTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency, _dSubTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency,
            _dDlTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency, _dPfTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency);

    /// <summary>
    /// Perturbation switch for the draft step (timing attribution only; the drafted token is garbage when non-zero): 1 skips the head MoE, 2 the LM head
    /// matmul, 4 the head attention, 8 the front (embedding, eh_proj), 16 the GR plumbing around the blocks.
    /// </summary>
    internal static int MtpDraftSkipMask { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MTP_DRAFT_SKIP"), out int skipMask) ? skipMask : 0;

    private sealed class MtpHead : IDisposable
    {
        public required VulkanQwen3MoeHybridTransformerModel Core;
        public required VulkanQwen4ExpGrWeights AttnGr, FfnGr, HeadGr;
        public required VulkanQwen3MoeMoeUpload.LayerBundle Moe;
        public required VulkanDevice.Buffer EhEmb, EhHid, Enorm, Hnorm;
        public required QuantizationType EhEmbQt, EhHidQt;
        public required VulkanDevice.Buffer E, A, HN, B, Pair, RFront, RWork;
        public required List<nint> Owned;
        public GgufFile? OwnedFile;
        /// <summary>Edge0 draft-vocab subset (#2013); null when the pack's LM head is not a Q8_0 matrix the row kernel reads, or the kernel is missing.</summary>
        public Edge0DraftVocabHead? DraftVocab;
        /// <summary>Layer index of the head's attention block inside <see cref="Core"/> (0 for the real head's one-layer core).</summary>
        public int AttnLayer;
        /// <summary>Stand-in head (benchmarking): core, MoE bundle and GR weights belong to the trunk and are not disposed here.</summary>
        public bool SharedWithTrunk;

        public void Dispose()
        {
            DraftVocab?.Dispose();
            if (SharedWithTrunk)
            {
                EhEmb.Dispose(); EhHid.Dispose(); Enorm.Dispose(); Hnorm.Dispose();
                E.Dispose(); A.Dispose(); HN.Dispose(); B.Dispose(); Pair.Dispose(); RFront.Dispose(); RWork.Dispose();
                foreach (nint p in Owned) NativeMemory.AlignedFree((void*)p);
                Owned.Clear();
                return;
            }
            Moe.Dispose(); AttnGr.Dispose(); FfnGr.Dispose(); HeadGr.Dispose();
            EhEmb.Dispose(); EhHid.Dispose(); Enorm.Dispose(); Hnorm.Dispose();
            E.Dispose(); A.Dispose(); HN.Dispose(); B.Dispose(); Pair.Dispose(); RFront.Dispose(); RWork.Dispose();
            Core.Dispose();
            foreach (nint p in Owned) NativeMemory.AlignedFree((void*)p);
            Owned.Clear();
            OwnedFile?.Dispose();
        }
    }

    // ───────────────────────────── head loading ─────────────────────────────

    /// <inheritdoc/>
    public bool HasMtpHead => _mtp is not null;

    /// <inheritdoc/>
    public bool CanAttachMtpHead => _tier is null;

    /// <inheritdoc/>
    public void AttachMtpHead(string path)
    {
        var file = GgufFile.Open(path);
        try { AttachMtpHead(file, ownsFile: true); }
        catch { file.Dispose(); throw; }
    }

    /// <summary>
    /// Attaches the MTP head found in <paramref name="headFile"/> (the <c>blk.{NumLayers}.*</c> QSA + MoE block, its <c>nextn.*</c> tensors and
    /// head mixer) and uploads it to the device. Embedding and LM head are the trunk's.
    /// </summary>
    /// <param name="headFile">An opened GGUF carrying the head; must outlive the model unless <paramref name="ownsFile"/>.</param>
    /// <param name="ownsFile">Dispose <paramref name="headFile"/> with the model.</param>
    public void AttachMtpHead(GgufFile headFile, bool ownsFile = false) => AttachMtpHead(headFile, ownsFile, edge0Head: null);

    /// <summary>
    /// Opens the Edge0 draft head in <paramref name="mtpDir"/> (<c>dense.txt</c> / <c>dense.bin</c> / <c>experts.bin</c> / <c>draft_vocab.bin</c>, G6 #1990), maps it in place (on UMA the
    /// planar Q2_0 experts are imported, not copied) and attaches it through the ordinary head path; the model owns the pack.
    /// </summary>
    /// <param name="mtpDir">The <c>mtp</c> folder of the Edge0 model.</param>
    public void AttachEdge0MtpHead(string mtpDir)
    {
        var pack = DotLLM.Models.Edge0.Edge0MtpPack.Open(mtpDir, Config.VocabSize,
            importableViews: _device.HasExternalMemoryHost && !VulkanWeightImportPolicy.IsDisabled);
        GgufFile? view = null;
        try
        {
            view = pack.BuildHeadGguf(Config, ggmlExpertBanks: false, trunk: _gguf, viewOwnsPack: true);
            AttachMtpHead(view, ownsFile: true, edge0Head: pack);
        }
        catch { if (view is not null) view.Dispose(); else pack.Dispose(); throw; }
    }

    private void AttachMtpHead(GgufFile headFile, bool ownsFile, DotLLM.Models.Edge0.Edge0MtpPack? edge0Head)
    {
        ArgumentNullException.ThrowIfNull(headFile);
        if (_mtp is not null) throw new InvalidOperationException("An MTP head is already attached.");
        if (_tier is not null) throw new NotSupportedException("An MTP head cannot be attached while the routed experts are tiered: a verify window of 5 rows touches 31-33 experts per layer.");
        if (_spvDir is null) throw new InvalidOperationException("The model was not built by BuildFromGguf (no SPIR-V directory).");
        var tensors = headFile.TensorsByName;
        var cfg = Qwen4ExpTensors.HeadConfig(Config, tensors);   // #1529: the head carries its own expert count
        IReadOnlyList<string> problems = Qwen4ExpTensors.FindProblems(tensors, cfg, includeTrunk: false, includeMtp: true, skeleton: edge0Head is not null);
        // "skeleton" drops the routed-expert tensors (read from the pack) but also expects the Edge0 skeleton's [embd, 1] spelling of the shared-expert gate; the head's is the stock [embd] (same bytes).
        // Only that shape spelling is waived: a MISSING shared-expert gate (or any other problem) still fails the attach.
        if (edge0Head is not null)
            problems = problems.Where(p => !(p.Contains("ffn_gate_inp_shexp.weight' has shape [", StringComparison.Ordinal) && p.Contains("expected [" + Config.HiddenSize + ", 1]", StringComparison.Ordinal))).ToList();
        if (problems.Count > 0)
            throw new InvalidDataException("qwen4exp MTP head tensor table does not match the contract: " +
                                           string.Join("; ", problems.Take(8)) + (problems.Count > 8 ? $"; (+{problems.Count - 8} more)" : ""));

        int il = Config.NumLayers, H = _hidden, S = _streams, hcDim = S * H;
        string b = $"blk.{il}.", n = b + "nextn.";
        long headBytes = 0, requantSaving = 0;
        foreach (var kv in tensors)
        {
            if (kv.Key is Qwen4ExpTensors.TokenEmbd or Qwen4ExpTensors.Output) continue;   // the trunk's embedding / LM head are used
            long rows = 1;
            for (int d = 1; d < kv.Value.Shape.Rank; d++) rows *= kv.Value.Shape[d];
            long bytes = Dequantize.RowByteSize(kv.Value.Shape[0], kv.Value.QuantizationType) * rows;
            headBytes += bytes;
            // What the routed banks would save as Q4_K (gate/up) / Q5_1 (down): see RequantBank.
            QuantizationType target = kv.Key.EndsWith("ffn_down_exps.weight", StringComparison.Ordinal) ? QuantizationType.Q5_1
                : kv.Key.EndsWith("ffn_gate_exps.weight", StringComparison.Ordinal) || kv.Key.EndsWith("ffn_up_exps.weight", StringComparison.Ordinal) ? QuantizationType.Q4_K
                : kv.Value.QuantizationType;
            if (target != kv.Value.QuantizationType && kv.Value.QuantizationType == QuantizationType.Q8_0
                && kv.Value.Shape[0] % (target == QuantizationType.Q4_K ? 256 : 32) == 0)
                requantSaving += bytes - Dequantize.RowByteSize(kv.Value.Shape[0], target) * rows;
        }
        if (edge0Head is not null && !edge0Head.ImportableViews) headBytes += DotLLM.Models.Edge0.Edge0MtpPack.Experts * DotLLM.Models.Edge0.Edge0MtpPack.ExpertBlobBytes;   // copied, not imported
        long snapBytes = DefaultSnapshotBytes();
        // #900: the Q8_0 head (~3 GiB) is what keeps MTP off the 79 GiB UD-Q4_K_XL; its routed banks re-quantised to Q4_K / Q5_1 save ~0.9 GiB and run the
        // fused single-token MoE chain. Mode 0 = never, 1 (default) = whenever the banks are Q8_0, 2 = only when the native head does not fit.
        bool requant = MtpHeadRequantMode == 1 && requantSaving > 0;
        if (MtpHeadRequantMode == 2 && requantSaving > 0 && !HeadroomFits(headBytes + snapBytes, out _))
            requant = true;
        if (requant) headBytes -= requantSaving;
        MtpHeadRequantized = requant;
        EnsureDeviceHeadroom(headBytes + snapBytes);
        var owned = new List<nint>();
        VulkanQwen3MoeHybridTransformerModel? core = null;
        VulkanQwen4ExpGrWeights? attnGr = null, ffnGr = null, headGr = null;
        VulkanQwen3MoeMoeUpload.LayerBundle? moe = null;
        VulkanDevice.Buffer? enorm = null, hnorm = null, ehEmb = null, ehHid = null;
        var bufs = new List<VulkanDevice.Buffer>();
        try
        {
            int nKv = tensors[b + "attn_k.weight"].Shape[1] / Config.HeadDim;
            var layers = new[]
            {
                new Qwen3MoeLayerWeights
                {
                    AttnNormWeight = [1f], PostAttnNormWeight = [1f], Gdn = null,
                    FullAttn = LoadAttention(b, headFile, tensors, nKv, Config.HeadDim),
                    Moe = LoadMoe(il, headFile, tensors, cfg, owned, requantRoutedBanks: requant, skipRoutedBanks: edge0Head is not null),
                },
            };
            // A one-layer attention core: the head's block reuses the validated QSA / MoE kernels. Its embedding table and LM head are never
            // read (the trunk's are used), so they are 1-row stand-ins that cost nothing.
            var headCfg = cfg with
            {
                NumLayers = 1, VocabSize = 1, NumKvHeads = nKv, NextnPredictLayers = 0,
                HybridLayout = new HybridLayerLayout
                {
                    LayerKind = [HybridLayerKind.Attention], HeadCountKv = [nKv], FeedForwardLength = [0],
                },
            };
            var tensorsT = _gguf.TensorsByName;
            var embDesc = tensorsT[Qwen4ExpTensors.TokenEmbd];
            nint embPtr = _gguf.TensorDataPointer(embDesc);
            core = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(
                _device, headCfg, layers, outputNormWeight: [1f], embPtr, embDesc.QuantizationType, 1, H, embPtr, embDesc.QuantizationType,
                _spvDir, nCpuMoeLayers: 0);
            if (core.Q4EnsureCapacity(AbsorbChunk)) core.Q4InvalidateCaches();

            long weightBytes = 0;
            QuantizationType embQt, hidQt;
            using (var staging = VulkanStagingBuffer.Create(_device, 64L << 20))
            {
                attnGr = VulkanQwen4ExpGrWeights.Upload(_device, staging, headFile, b + "hc_attn_norm.weight", b + "hc_attn_down.weight",
                    b + "hc_attn_up.weight", b + "hc_attn_inject.weight");
                ffnGr = VulkanQwen4ExpGrWeights.Upload(_device, staging, headFile, b + "hc_ffn_norm.weight", b + "hc_ffn_down.weight",
                    b + "hc_ffn_up.weight", b + "hc_ffn_inject.weight");
                headGr = VulkanQwen4ExpGrWeights.Upload(_device, staging, headFile, n + "hc_head_norm.weight", n + "hc_head_down.weight",
                    n + "hc_head_up.weight", inject: null);
                weightBytes += attnGr.Bytes + ffnGr.Bytes + headGr.Bytes;

                // eh_proj = cat(fc_embedding, fc_hidden) along the input axis: row o holds [fc_embedding(o, :), fc_hidden(o, :)], so each half of
                // every row is a whole number of quant blocks (H is a multiple of the block size) and the two halves split by row-wise byte copy.
                var eh = tensors[n + "eh_proj.weight"];
                if (eh.Shape[0] != 2 * H || eh.Shape[1] != H)
                    throw new InvalidDataException($"nextn.eh_proj is [{eh.Shape[0]}, {eh.Shape[1]}]; expected [{2 * H}, {H}].");
                long fullRow = Dequantize.RowByteSize(2 * H, eh.QuantizationType), halfRow = Dequantize.RowByteSize(H, eh.QuantizationType);
                if (fullRow != 2 * halfRow)
                    throw new NotSupportedException($"nextn.eh_proj quant {eh.QuantizationType} cannot be split at the embedding/hidden boundary.");
                nint pe, ph;
                if (edge0Head is not null && eh.QuantizationType == QuantizationType.Q8_0)
                {
                    // The Edge0 head ships the two halves as separate matrices (fc_embedding / fc_hidden): read them in place instead of splitting the joined view copy.
                    pe = edge0Head.Dense["fc_embedding.weight"].Pointer; ph = edge0Head.Dense["fc_hidden.weight"].Pointer;
                }
                else
                {
                    nint src = headFile.TensorDataPointer(eh);
                    pe = (nint)NativeMemory.AlignedAlloc((nuint)(halfRow * H), 64); ph = (nint)NativeMemory.AlignedAlloc((nuint)(halfRow * H), 64);
                    owned.Add(pe); owned.Add(ph);
                    for (int o = 0; o < H; o++)
                    {
                        Buffer.MemoryCopy((void*)(src + (nint)(o * fullRow)), (void*)(pe + (nint)(o * halfRow)), halfRow, halfRow);
                        Buffer.MemoryCopy((void*)(src + (nint)(o * fullRow + halfRow)), (void*)(ph + (nint)(o * halfRow)), halfRow, halfRow);
                    }
                }
                ehEmb = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(_device, staging, pe, eh.QuantizationType, H, H, false, out embQt, out long b1);
                ehHid = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(_device, staging, ph, eh.QuantizationType, H, H, false, out hidQt, out long b2);
                weightBytes += b1 + b2;
                enorm = VulkanQwen3MoeHybridWeights.UploadFloatArray(_device, staging, F32(headFile, tensors, n + "enorm.weight", H));
                hnorm = VulkanQwen3MoeHybridWeights.UploadFloatArray(_device, staging, F32(headFile, tensors, n + "hnorm.weight", hcDim));
            }
            Edge0MtpExperts? mtpExperts = null;
            if (edge0Head is not null)
            {
                core.Q4AttachMtpPlanar(MoeIndexedPlanarQ2MmvqKernel.TryCreate(_device, _spvDir)
                    ?? throw new NotSupportedException("The Edge0 MTP head needs the planar Q2_0 MMVQ kernel (integer dot product, wave32)."));
                using var expStaging = VulkanStagingBuffer.Create(_device, 64L << 20);
                mtpExperts = Edge0MtpExperts.Upload(_device, expStaging, edge0Head);
            }
            moe = VulkanQwen3MoeMoeUpload.UploadLayer(_device, layers[0].Moe, H, residentQuant: true, sharedPackedDefault: SharedPackedDefault, mtpExperts: mtpExperts);

            long rowBytes = (long)hcDim * 4;
            VulkanDevice.Buffer Scratch(long bytes) { var x = _device.AllocateDeviceLocal(bytes); bufs.Add(x); return x; }
            var head = new MtpHead
            {
                Core = core, AttnGr = attnGr, FfnGr = ffnGr, HeadGr = headGr, Moe = moe,
                EhEmb = ehEmb!, EhHid = ehHid!, Enorm = enorm!, Hnorm = hnorm!, EhEmbQt = embQt, EhHidQt = hidQt,
                E = Scratch((long)AbsorbChunk * H * 4), A = Scratch((long)AbsorbChunk * H * 4),
                HN = Scratch(AbsorbChunk * rowBytes), B = Scratch(AbsorbChunk * rowBytes),
                Pair = Scratch(AbsorbChunk * rowBytes), RFront = Scratch(AbsorbChunk * rowBytes), RWork = Scratch(AbsorbChunk * rowBytes),
                Owned = owned, OwnedFile = ownsFile ? headFile : null,
            };
            if (edge0Head is not null && edge0Head.DraftVocab.Length > 0)
            {
                var w = _core.Q4Weights;
                // The pack checks the ids against the tokenizer vocabulary; the shader indexes LM-head rows unchecked, so bound them by the head's row count too.
                if (edge0Head.DraftVocab.Max() >= w.OutputOutputDim)
                    Console.Error.WriteLine($"[dotLLM] Edge0 draft vocabulary names a token beyond the LM head's {w.OutputOutputDim} rows; drafting over the full vocabulary.");
                else if (w.OutputDeviceQuantType == QuantizationType.Q8_0 && (w.OutputInputDim & 31) == 0 && _core.Q4AttachDraftRows(_spvDir))
                {
                    using var vstaging = VulkanStagingBuffer.Create(_device, 4L << 20);
                    head.DraftVocab = Edge0DraftVocabHead.Create(_device, vstaging, edge0Head.DraftVocab);
                }
            }
            // The head's absorb chunk and the trunk's embedding gather / GR plumbing both run AbsorbChunk rows: size the trunk scratch up front.
            EnsureScratch(AbsorbChunk);
            if (_core.Q4EnsureCapacity(AbsorbChunk)) { _gr.InvalidateDescriptorCache(); _argMax?.InvalidateDescriptorCache(); _groupRms.InvalidateDescriptorCache(); _sigmoidGate.InvalidateDescriptorCache(); }
            _mtp = head;
            // Allocate the verify snapshots NOW: an out-of-memory belongs at attach time (where the caller declines speculation), not mid-decode.
            if (SupportsRecurrentRowSnapshots) { if (LegacySnapshots) EnsureRowSnapshots(4); else EnsureReplayRecord(DefaultSnapshotRows); }
            DraftLmHead();   // an opted-in draft LM-head copy is quantised and uploaded here, not inside the first draft step's recording
            if (Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_VERBOSE") == "1")
                Console.Error.WriteLine($"[dotLLM] qwen4exp MTP head attached: {weightBytes / (1024.0 * 1024.0):F0} MiB of dense head weights");
        }
        catch
        {
            moe?.Dispose(); attnGr?.Dispose(); ffnGr?.Dispose(); headGr?.Dispose(); core?.Dispose();
            enorm?.Dispose(); hnorm?.Dispose(); ehEmb?.Dispose(); ehHid?.Dispose();
            foreach (var x in bufs) x.Dispose();
            foreach (nint p in owned) NativeMemory.AlignedFree((void*)p);
            throw;
        }
    }


    /// <summary>
    /// BENCHMARKING AID, not a quality feature: attaches a stand-in head built from the trunk's own QSA layer <paramref name="trunkLayer"/>
    /// (its attention, MoE bank and gated-residual modules, shared with the trunk) with a random <c>eh_proj</c>. It costs the same per draft
    /// step as the real head (a QSA + 512-expert MoE block, the trunk's LM head) but needs only ~60 MB of extra device memory, so the round
    /// time of the whole speculative path can be measured on a checkpoint that leaves no room for the real head (UD-Q4_K_XL fills this
    /// box's device budget). Its drafts are noise: use the real head for acceptance.
    /// </summary>
    /// <param name="trunkLayer">Index of a QSA layer of the trunk.</param>
    public void AttachStandInMtpHead(int trunkLayer)
    {
        if (_mtp is not null) throw new InvalidOperationException("An MTP head is already attached.");
        if ((uint)trunkLayer >= (uint)Config.NumLayers || Config.HybridLayout!.LayerKind[trunkLayer] == HybridLayerKind.GatedDeltaNet)
            throw new ArgumentOutOfRangeException(nameof(trunkLayer), "The stand-in head needs a QSA layer.");
        int H = _hidden, S = _streams, hcDim = S * H;
        var owned = new List<nint>();
        var bufs = new List<VulkanDevice.Buffer>();
        VulkanDevice.Buffer Scratch(long bytes) { var x = _device.AllocateDeviceLocal(bytes); bufs.Add(x); return x; }
        try
        {
            long rowBytes = (long)hcDim * 4;
            long q8Bytes = (long)H * (H / 32) * 34;
            nint raw = (nint)NativeMemory.AlignedAlloc((nuint)q8Bytes, 64);
            owned.Add(raw);
            var rnd = new Random(1234);
            var blk = new byte[34];
            for (long i = 0; i < (long)H * (H / 32); i++)
            {
                rnd.NextBytes(blk);
                BitConverter.TryWriteBytes(blk.AsSpan(0, 2), (Half)0.004f);
                Marshal.Copy(blk, 0, raw + (nint)(i * 34), 34);
            }
            VulkanDevice.Buffer ehEmb, ehHid, enorm, hnorm;
            QuantizationType q1, q2;
            using (var staging = VulkanStagingBuffer.Create(_device, 64L << 20))
            {
                ehEmb = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(_device, staging, raw, QuantizationType.Q8_0, H, H, false, out q1, out _);
                ehHid = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(_device, staging, raw, QuantizationType.Q8_0, H, H, false, out q2, out _);
                enorm = VulkanQwen3MoeHybridWeights.UploadFloatArray(_device, staging, Enumerable.Repeat(1f, H).ToArray());
                hnorm = VulkanQwen3MoeHybridWeights.UploadFloatArray(_device, staging, Enumerable.Repeat(1f, hcDim).ToArray());
            }
            _mtp = new MtpHead
            {
                Core = _core, AttnGr = _attnGr[trunkLayer], FfnGr = _ffnGr[trunkLayer], HeadGr = _headGr, Moe = _moe[trunkLayer],
                EhEmb = ehEmb, EhHid = ehHid, Enorm = enorm, Hnorm = hnorm, EhEmbQt = q1, EhHidQt = q2,
                E = Scratch((long)AbsorbChunk * H * 4), A = Scratch((long)AbsorbChunk * H * 4),
                HN = Scratch(AbsorbChunk * rowBytes), B = Scratch(AbsorbChunk * rowBytes),
                Pair = Scratch(AbsorbChunk * rowBytes), RFront = Scratch(AbsorbChunk * rowBytes), RWork = Scratch(AbsorbChunk * rowBytes),
                Owned = owned, AttnLayer = trunkLayer, SharedWithTrunk = true,
            };
            EnsureScratch(AbsorbChunk);
            if (_core.Q4EnsureCapacity(AbsorbChunk)) { _gr.InvalidateDescriptorCache(); _argMax?.InvalidateDescriptorCache(); _groupRms.InvalidateDescriptorCache(); _sigmoidGate.InvalidateDescriptorCache(); }
            if (SupportsRecurrentRowSnapshots) { if (LegacySnapshots) EnsureRowSnapshots(4); else EnsureReplayRecord(DefaultSnapshotRows); }
        }
        catch
        {
            foreach (var x in bufs) x.Dispose();
            foreach (nint p in owned) NativeMemory.AlignedFree((void*)p);
            throw;
        }
    }


    /// <summary>
    /// Refuses, with numbers, an attach that would not fit the device-local heap next to the resident trunk. This is a pure estimate and never
    /// touches the device on purpose: on this box the released trunk (UD-Q4_K_XL, ~69 GiB) fills the 69.8 GiB device-local heap, a further
    /// upload spills into the shared heap and then fails at the next submit with out-of-memory, and after one such failure EVERY later
    /// allocation fails (measured: even a 113 MiB sequence state) - so the only safe check is the one that runs before anything is allocated.
    /// <c>DOTLLM_VK_ALLOW_OVERCOMMIT=1</c> skips it (same switch as the load-time residency gate).
    /// </summary>
    private void EnsureDeviceHeadroom(long headBytes)
    {
        if (!HeadroomFits(headBytes, out string? message))
            throw new NotSupportedException(message);
    }

    /// <summary>
    /// Env <c>DOTLLM_MTP_HEAD_REQUANT</c>: 0 = keep the head's native routed-bank quantisation, 1 (default) = re-quantise a Q8_0 head's routed banks (Q4_K
    /// gate/up, Q5_1 down), 2 = only when the native head does not fit the device. Measured on UD-IQ4_XS (Vulkan, Strix Halo): the Q8_0 head's MoE ran the
    /// general serial path, 10.5 ms of a 13.9 ms draft step; re-quantised it takes the fused single-token chain, draft step 4.1 ms, with the same drafts
    /// (tokens per round 3.26 / 3.10 / 4.23 / 4.10 vs 3.26 / 3.02 / 4.23 / 4.10) and MTP K=4 from 1.17x to 1.56x of plain decode.
    /// </summary>
    internal static int MtpHeadRequantMode { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MTP_HEAD_REQUANT"), out int rq) ? rq : 1;

    /// <summary>True when the attached head's routed banks were re-quantised at attach (see <see cref="MtpHeadRequantMode"/>).</summary>
    public bool MtpHeadRequantized { get; private set; }

    /// <summary>
    /// Test hook / switch for the second-device canary (see <see cref="VulkanHeadroomCanary"/>). Env <c>DOTLLM_MTP_HEADROOM_CANARY=0</c> turns it off, leaving only
    /// the arithmetic estimate.
    /// </summary>
    internal static Func<VulkanDevice, long, HeadroomProbeResult>? HeadroomProbe { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_MTP_HEADROOM_CANARY") == "0" ? null : VulkanHeadroomCanary.Probe;

    private bool HeadroomFits(long headBytes, out string? message)
    {
        message = null;
        // #880: compare like with like. The capacity is what the device can really hold resident (UMA: device-local heap PLUS the shared
        // heap the trunk already spills into; discrete: VRAM only), the trunk is what this process holds in those same heaps, and other
        // processes' GPU memory is subtracted. The usable capacity is the OS limit (UMA: ~0.64 x RAM), not the sum of the advertised
        // heaps, and the allocation that crosses it does not fail - the NEXT submit does, and the device is then unusable.
        long local = VulkanMemoryCapacity.UsableCapacityBytes(_device.ResidentCapacityBytes(),
            GC.GetGCMemoryInfo().TotalAvailableMemoryBytes, _device.PhysicalDeviceTypeValue);
        long live = _device.ResidentLiveBytes();
        long others = _device.ReadOtherProcessPressure()?.OtherBytes ?? 0;
        // #820: only what is NOT resident yet counts. The per-forward scratch (DOTLLM_VK_PLANNED_ROWS) is allocated at load and is already in
        // `live`; the old estimate added a flat 1 GiB for it again (and KV at full capacity without the indexer), which alone made the 79 GiB
        // UD-Q4_K_XL decline a head that measured +2.08 GiB in total.
        double kvBytesPerElement = KvElementBytes(InstanceKvStorage, _tqConst?.Layout);
        long context = Qwen4ExpResidencyPlan.ContextBytes(Config, _kvCapacity, kvBytesPerElement);
        // the head's own one-layer K/V (CreateMtpState): the trunk's TurboQuant codec, F16 (D6, PRECISION.md Q9), or F32 only for an explicit F32 baseline
        double headElemBytes = _tqConst is not null ? KvElementBytes(VulkanKvStorage.Tq, _tqConst.Layout) : InstanceKvStorage == VulkanKvStorage.F32 ? 4.0 : 2.0;
        long headKv = (long)(2.0 * _kvCapacity * Config.NumKvHeads * Config.HeadDim * headElemBytes);
        long absorb = (long)AbsorbChunk * _streams * _hidden * 4 * 8;
        var est = new Qwen4ExpMtpAttachEstimate(live, headBytes, context + headKv, absorb, others, local);
        bool trace = Environment.GetEnvironmentVariable("DOTLLM_MTP_TRACE") == "1" || Environment.GetEnvironmentVariable("DOTLLM_VULKAN_MEM_TRACE") == "1";
        if (trace) Console.Error.WriteLine("[mtp-attach] " + est.Describe());
        if (AllowOvercommit)
        {
            if (trace) Console.Error.WriteLine("[mtp-attach] DOTLLM_VK_ALLOW_OVERCOMMIT=1: not enforced.");
            return true;
        }
        // The arithmetic cannot see the OS limit drifting (81.4 GiB then 73.9 GiB on the same idle box), so ask the driver: allocate and touch
        // what the attach would add on a second device. Only that device is poisoned if it fails.
        HeadroomProbeResult? probe = null;
        if (HeadroomProbe is { } run)
        {
            // DOTLLM_MTP_HEADROOM_EXTRA_MIB is a diagnostic: it asks the probe for that much more, which makes "the head does not fit" reproducible on demand
            // (a competing process only takes memory from this one when it arrives AFTER the load; an earlier allocation that sits idle is evicted).
            long extra = long.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MTP_HEADROOM_EXTRA_MIB"), out long xm) && xm > 0 ? xm << 20 : 0;
            probe = run(_device, est.ProbeBytes + extra);
            if (trace) Console.Error.WriteLine("[mtp-attach] " + probe.Value.Describe());
        }
        var verdict = est.Decide(probe);
        if (trace) Console.Error.WriteLine("[mtp-attach] verdict: " + (verdict.Fits ? "fits" : "refused") + " (" + verdict.Reason + ")");
        if (verdict.Fits) return true;
        message = "The MTP head does not fit the device next to the resident trunk: " + verdict.Reason +
                  ". A failed upload would leave the device unable to allocate at all, so the head is not attached and decoding continues WITHOUT speculation. " +
                  "Use a smaller trunk quantisation, close other GPU consumers, lower DOTLLM_VK_QWEN4EXP_CONTEXT, or set DOTLLM_VK_ALLOW_OVERCOMMIT=1 to try anyway.";
        return false;
    }

    /// <summary>Verify rows the replay record is allocated for at attach (#2291: ~1.8 MiB per row on the released size, so a 16-row window is ~29 MiB; larger rounds grow it).</summary>
    internal const int DefaultSnapshotRows = 16;

    private long DefaultSnapshotBytes()
    {
        if (!SupportsRecurrentRowSnapshots) return 0;
        return _core.Q4ReplayRecordBytes(_defaultState.Gdn.NumGdnLayers, DefaultSnapshotRows);
    }

    // ───────────────────────────── IModel MTP surface ─────────────────────────────

    /// <inheritdoc/>
    public bool SupportsMtp => _mtp is not null;

    /// <inheritdoc/>
    /// <remarks>A weight-bandwidth-bound 6B-active MoE: MTP is tried first and the gate still re-measures (same prior as the CPU oracle).</remarks>
    public long MtpGatePriorBytes => long.MaxValue;

    /// <inheritdoc/>
    /// <remarks>
    /// 2, measured on Strix Halo Vulkan with Qwen4-35B-A3B UD-Q4_K_M + the Q8_0 head, 4 prompts x 128 tokens x 3 runs (#2239): fixed K=1 / 2 / 3 / 4 ran at
    /// 1.30 / 1.30 / 1.08 / 0.99 times plain decode. Draft positions 3 and 4 accept 0.3 and 0.15, and a 4-row verify plus the extra head step costs about 13 ms
    /// more than K=2's 3-row round, so a third draft position does not pay. The adaptive controller still moves K below this cap.
    /// </remarks>
    public int MtpPreferredDraftTokens => 2;

    /// <inheritdoc/>
    public IMtpState? CreateMtpState() => CreateMtpState(Config.MaxSequenceLength);

    /// <inheritdoc/>
    public IMtpState? CreateMtpState(int maxSequenceLength)
    {
        if (_mtp is not { } h) return null;
        int len = Math.Min(maxSequenceLength, _kvCapacity);
        return new VulkanQwen4ExpMtpState(_device, CreateHeadKvCache(h, len), _streams * _hidden, len);
    }

    /// <summary>
    /// The head's own one-layer K/V cache (eager, never grows). Same format family as the trunk: the trunk's TurboQuant codec (bits, norm format and both
    /// seeds, #2299; the head has the trunk's head dim and KV head count, checked), else F16 (D6, PRECISION.md Q9: no F32 K/V on a hot path), or F32 only
    /// when the instance is explicitly F32 (the A/B baseline). Rollback is a length change in every format: rows past it are overwritten by the next write.
    /// </summary>
    private VulkanNemotronHKvCache CreateHeadKvCache(MtpHead h, int len)
    {
        if (_tqConst is { } tq)
        {
            var hl = h.Core.Config;
            if (hl.NumKvHeads != tq.Layout.NumKvHeads || hl.HeadDim != tq.Layout.HeadDim)
                throw new NotSupportedException($"The MTP head has {hl.NumKvHeads} KV heads x {hl.HeadDim}; the trunk's TurboQuant layout is {tq.Layout.NumKvHeads} x {tq.Layout.HeadDim}.");
            h.Core.Q4EnsureTurboQuantKernels(tq.Layout);
            return h.Core.Q4CreateKvCache(len, tq);
        }
        if (InstanceKvStorage == VulkanKvStorage.F32 || HeadKvF32) return h.Core.Q4CreateKvCache(len);
        try { h.Core.Q4EnsureF16HeadKernels(); }
        catch (Exception e) when (e is NotSupportedException or FileNotFoundException)
        {
            // A build without the F16 narrow-KV SPIR-V keeps the F32 head cache instead of failing every request; said once, loudly (every tracked blob ships, so this is a damaged install).
            if (Interlocked.Exchange(ref s_f16HeadFallbackWarned, 1) == 0)
                Console.Error.WriteLine($"[dotLLM] warning: the F16 MTP head cache needs the narrow-KV SPIR-V ({e.Message}); the MTP head keeps its F32 K/V cache (2x the bytes). Reinstall or rebuild the Vulkan SPIR-V blobs.");
            return h.Core.Q4CreateKvCache(len);
        }
        return h.Core.Q4CreateKvCache(len, VulkanKvStorage.F16);
    }

    private static int s_f16HeadFallbackWarned;

    /// <summary>Environment switch for the Vulkan qwen4exp MTP head's own K/V format (#2299 D6): <c>f32</c> stores it in F32, the pre-D6 layout. It exists only as the reference arm of the acceptance A/B; FP32 storage is not a serving fallback (#1107).</summary>
    internal const string MtpKvEnvVar = "DOTLLM_VK_Q4E_MTP_KV";

    /// <summary>Reference arm only (#2299 D6): true keeps the head's K/V cache in F32 on a non-TurboQuant instance. Defaults to <c>DOTLLM_VK_Q4E_MTP_KV=f32</c>.</summary>
    internal static bool HeadKvF32 { get; set; } = string.Equals(Environment.GetEnvironmentVariable(MtpKvEnvVar), "f32", StringComparison.OrdinalIgnoreCase);

    private VulkanQwen4ExpMtpState? RequireMtpState(IMtpState? state)
    {
        if (state is null || _mtp is null) return null;   // capability off: a state handed to a head-less model is a silent no-op
        return state as VulkanQwen4ExpMtpState
            ?? throw new ArgumentException($"qwen4exp on Vulkan needs a VulkanQwen4ExpMtpState; got {state.GetType().Name}.", nameof(state));
    }

    /// <inheritdoc/>
    /// <remarks>Model-owned state. Returns a logit row per input position while the batch is a verify-sized one (at most 32 rows), else the last row.</remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                           IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
    {
        return ForwardCore(tokenIds, positions, deviceId, _defaultState, kvCache, lastTokenLogitsOnly: false, mtp: RequireMtpState(mtpState),
                           allRows: tokenIds.Length <= VulkanQwen4ExpMtpState.CaptureRows, adapter: adapter);
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                           IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        return ForwardCore(tokenIds, positions, deviceId, _defaultState, kvCache, lastTokenLogitsOnly, mtp: RequireMtpState(mtpState),
                           allRows: !lastTokenLogitsOnly && tokenIds.Length <= VulkanQwen4ExpMtpState.CaptureRows, adapter: adapter);
    }

    // ───────────────────────────── recurrent row snapshots ─────────────────────────────

    /// <inheritdoc/>
    public bool SupportsDeviceGreedyVerify => _mtp is not null && DeviceArgMax && EnsureArgMax() is not null;

    /// <summary>
    /// #2239 V3b: greedy verify rows and MTP draft steps reduce the logits to their argmax on the device (<c>argmax_rows_f32</c>) and read back one id per
    /// row. On by default; <c>DOTLLM_VK_Q4E_DEVICE_ARGMAX=0</c> (or setting this) reads the logits back and takes the argmax on the host.
    /// </summary>
    public static bool DeviceArgMax { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_DEVICE_ARGMAX") != "0";

    /// <inheritdoc/>
    public void ForwardGreedyArgMax(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                                    IMtpState? mtpState, bool recurrentRowSnapshots, Span<int> argMaxIds)
    {
        if (!SupportsDeviceGreedyVerify) throw new NotSupportedException("Device greedy verify is unavailable (no head, switched off, or argmax_rows_f32.spv missing).");
        if (argMaxIds.Length < tokenIds.Length) throw new ArgumentException("One id slot per row is needed.", nameof(argMaxIds));
        if (recurrentRowSnapshots && !SupportsRecurrentRowSnapshots)
            throw new NotSupportedException("The GDN snapshot scan kernel is unavailable (SupportsRecurrentRowSnapshots=false).");
        if (recurrentRowSnapshots) SnapshotForwards++;
        using var _ = ForwardCore(tokenIds, positions, deviceId, _defaultState, kvCache, lastTokenLogitsOnly: false, mtp: RequireMtpState(mtpState),
                                  snapRows: recurrentRowSnapshots ? (LegacySnapshots ? Math.Max(tokenIds.Length - 1, 0) : tokenIds.Length) : 0, allRows: true,
                                  argMaxOut: argMaxIds.Slice(0, tokenIds.Length));
    }

    /// <inheritdoc/>
    public bool SupportsRecurrentRowSnapshots => LegacySnapshots
        ? _spvDir is not null && Config.GdnConfig is { } g && g.DState <= 128 && GdnScanMultiTokenSnapshotF32Kernel.IsAvailable(_spvDir)
        : Config.GdnConfig is not null && _core.Q4Kernels.GdnScanMultiToken.SupportsReadOnly;

    /// <inheritdoc/>
    /// <remarks>
    /// Read-only verify (#2291, as #1194 on the dense host): the verify forward leaves the GDN and conv state untouched and records each row's scan inputs
    /// and the conv windows (~1.8 MiB per row on the released size, against ~113 MiB per row of F32 state the snapshot twin kept). The accepted rows (all, unless a
    /// rollback lowers it) are replayed into the live state in place by the shipping multi-token scan at the head of the next forward, so the state is the one that scan
    /// would have left. The n-gram branch's hash window / conv history are still recorded per row (kilobytes).
    /// </remarks>
    public ITensor ForwardWithRecurrentSnapshots(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                                                 IKvCache? kvCache, IMtpState? mtpState)
    {
        if (!SupportsRecurrentRowSnapshots)
            throw new NotSupportedException("The GDN snapshot scan kernel is unavailable (SupportsRecurrentRowSnapshots=false).");
        if (tokenIds.Length > VulkanQwen4ExpIndexerState.MaxRowRestoreRows(_q4.IndexerBlockSize))
            throw new NotSupportedException($"A row-snapshot verify forward of {tokenIds.Length} rows exceeds the {VulkanQwen4ExpIndexerState.MaxRowRestoreRows(_q4.IndexerBlockSize)} rows whose indexer tail the raw-key ring can restore (#2306).");
        SnapshotForwards++;
        return ForwardCore(tokenIds, positions, deviceId, _defaultState, kvCache, lastTokenLogitsOnly: false, mtp: RequireMtpState(mtpState),
                           snapRows: LegacySnapshots ? Math.Max(tokenIds.Length - 1, 0) : tokenIds.Length, allRows: true);
    }

    /// <inheritdoc/>
    public void RestoreRecurrentStateToRow(int row)
    {
        if (!_snapValid || (uint)row > (uint)_snapRowsRecorded || (!LegacySnapshots && row == _snapRowsRecorded))
            throw new InvalidOperationException(
                $"No recurrent snapshot for row {row}: the last ForwardWithRecurrentSnapshots recorded {(_snapValid ? _snapRowsRecorded : 0)} " +
                "row(s), or a later forward invalidated them.");
        if (!LegacySnapshots && row == _snapRowsRecorded - 1) return;   // every row accepted: the commit the verify queued already covers them
        if (LegacySnapshots && row == _snapRowsRecorded) return;

        long tr0 = System.Diagnostics.Stopwatch.GetTimestamp();
        var st = _defaultState;
        if (!LegacySnapshots) st.PendingCommitRows = row + 1;   // #2291: replay only the accepted rows into the live GDN / conv state
        st.PendingRestoreRow = row;       // the n-gram history restore (and the test counters) follow the rollback
        if (!LazyRestore) FlushPendingRestore();
        st.Ple?.RestoreRow(row);
        st.Length = _snapBase + row + 1;
        _snapValid = false;
        SnapshotRestores++;
        _restoreTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tr0;
    }

    /// <summary>
    /// #2239 V3b: a rollback to a verify row only marks the row (<see cref="VulkanQwen4ExpSequenceState.PendingRestoreRow"/>); the snapshot-to-live copies are
    /// recorded at the head of the next forward's first command buffer, saving a submission + fence wait and the host gap per rejected round. The
    /// copies and their order are unchanged, so the state is the same bits. On by default; <c>DOTLLM_VK_Q4E_MTP_LAZY_RESTORE=0</c> (or setting this)
    /// restores the immediate submission.
    /// </summary>
    public static bool LazyRestore { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_MTP_LAZY_RESTORE") != "0";

    /// <summary>Records the pending snapshot-to-live copies of <paramref name="st"/> into <paramref name="cmd"/> and clears the mark.</summary>
    private void RecordPendingRestoreLegacy(nint cmd, VulkanQwen4ExpSequenceState st)
    {
        int row = st.PendingRestoreRow;
        if (row < 0) return;
        var snap = _snapGdn ?? throw new InvalidOperationException("A recurrent restore is pending but the row snapshots are gone.");
        long stateBytes = (long)st.Gdn.GdnStateElements * sizeof(float), convBytes = (long)st.Gdn.ConvStateElements * sizeof(float);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        for (int l = 0; l < st.Gdn.NumGdnLayers; l++)
        {
            if (stateBytes > 0)
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, snap.Gdn[l], st.Gdn.GetGdnStateBuffer(l), (ulong)(row * stateBytes), 0, (ulong)stateBytes);
            if (convBytes > 0)
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, snap.Conv[l], st.Gdn.GetConvStateBuffer(l), (ulong)(row * convBytes), 0, (ulong)convBytes);
        }
        if (st.PleOnDevice == true && st.PleDev is { } pd)
        {
            // #2239: the PLE conv history after verify row `row` = rows row+1 .. row+HistRows of [pre-verify history ; the verify forward's normed rows]. The pre-verify
            // history is the ping-pong buffer the verify forward did NOT write; the normed rows are the (unchanged) PLE scratch.
            _pleDev!.RecordHistory(cmd, pd.Other, pd.Live, VulkanQwen4ExpPleDevice.RestoreShift(row), pd.Fmt);
        }
        KernelSupport.ComputeTransferFullBarrier(cmd);
        st.PendingRestoreRow = -1;
        DeferredRestores++;
    }

    /// <summary>
    /// Records the pending commit of the read-only verify's accepted rows (#2291) and, after a rollback, the n-gram history restore into <paramref name="cmd"/>, and clears
    /// the marks.
    /// </summary>
    private void RecordPendingRestore(nint cmd, VulkanQwen4ExpSequenceState st)
    {
        if (LegacySnapshots) { RecordPendingRestoreLegacy(cmd, st); return; }
        int rollbackRow = st.PendingRestoreRow, commit = st.PendingCommitRows;
        if (commit >= 0)
        {
            var rec = _replay ?? throw new InvalidOperationException("A recurrent commit is pending but the replay record is gone.");
            if (commit > rec.Capacity) throw new InvalidOperationException($"A commit of {commit} rows exceeds the replay record's {rec.Capacity}.");
            int n = MutantCommit switch
            {
                CommitMutant.SkipLastAccepted => commit - 1,                    // forgets the last accepted row
                CommitMutant.ReplayRejected => Math.Min(commit + 1, rec.Rows),  // applies the first rejected row too
                _ => commit,
            };
            int convRow = MutantCommit == CommitMutant.ConvFromWrongRow ? Math.Max(commit - 2, 0) : commit - 1;
            if (n > 0) _core.Q4RecordGdnReplay(cmd, rec, st.Gdn, n, convRow);
        }
        if (rollbackRow >= 0 && st.PleOnDevice == true && st.PleDev is { } pd)
        {
            // #2239: the PLE conv history after verify row `row` = rows row+1 .. row+HistRows of [pre-verify history ; the verify forward's normed rows]. The pre-verify
            // history is the ping-pong buffer the verify forward did NOT write; the normed rows are the (unchanged) PLE scratch.
            _pleDev!.RecordHistory(cmd, pd.Other, pd.Live, VulkanQwen4ExpPleDevice.RestoreShift(rollbackRow), pd.Fmt);
        }
        KernelSupport.ComputeTransferFullBarrier(cmd);
        st.PendingRestoreRow = -1;
        st.PendingCommitRows = -1;
        if (rollbackRow >= 0) DeferredRestores++;
    }

    /// <summary>Test hook: the model-owned state's GDN recurrent state of GDN ordinal <paramref name="ordinal"/> (a pending lazy restore is applied first).</summary>
    internal float[] DownloadGdnStateForTests(int ordinal)
    {
        FlushPendingRestore();
        var g = _defaultState.Gdn;
        var host = new float[g.GdnStateElements];
        _device.Download(g.GetGdnStateBuffer(ordinal), host);
        return host;
    }

    /// <summary>Test hook: the model-owned state's conv window of GDN ordinal <paramref name="ordinal"/> (a pending commit is applied first).</summary>
    internal float[] DownloadConvStateForTests(int ordinal)
    {
        FlushPendingRestore();
        var g = _defaultState.Gdn;
        var host = new float[g.ConvStateElements];
        _device.Download(g.GetConvStateBuffer(ordinal), host);
        return host;
    }

    /// <summary>Test hook: restores whose copies were recorded into a later forward (or flushed) rather than submitted on their own.</summary>
    internal long DeferredRestores { get; private set; }

    /// <summary>Applies a pending lazy restore of the model-owned state now (its own submission). Needed before anything reads the GDN state outside a forward.</summary>
    internal void FlushPendingRestore()
    {
        var st = _defaultState;
        if (st.PendingRestoreRow < 0 && st.PendingCommitRows < 0) return;
        bool rollback = st.PendingRestoreRow >= 0;
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        RecordPendingRestore(ctx.CommandBuffer, st);
        ctx.SubmitAndWait();
        if (rollback) DeferredRestores--;   // counted as an immediate restore
    }

    /// <summary>
    /// #2239 V3b: the verify's snapshot scan mirrors the decode scan's arm (row-split at d_state 128). <c>DOTLLM_VK_Q4E_SNAP_MIRROR=0</c> (or setting this)
    /// restores the old LDS-fused twin (A/B and identity diagnostics only: its state differs from 1-row decode by re-association ULPs).
    /// </summary>
    internal static bool SnapMirrorDecode { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_SNAP_MIRROR") != "0";

    private bool _snapKernelMirrors;

    private GdnScanMultiTokenSnapshotF32Kernel CreateSnapKernel()
    {
        _snapKernelMirrors = SnapMirrorDecode;
        return _snapKernelMirrors
            ? GdnScanMultiTokenSnapshotF32Kernel.Create(_device, _spvDir!, _core.Q4Kernels.GdnScanMultiToken.ActiveVariant, Config.GdnConfig!.Value.DState)
            : GdnScanMultiTokenSnapshotF32Kernel.Create(_device, _spvDir!);
    }

    private Q4GdnRowSnapshots EnsureRowSnapshots(int rows)
    {
        if (_snapKernel is not null && _snapKernelMirrors != SnapMirrorDecode)
        {
            _snapKernel.Dispose();
            _snapKernel = CreateSnapKernel();
            if (_snapGdn is { } old) _snapGdn = new Q4GdnRowSnapshots { Kernel = _snapKernel, Gdn = old.Gdn, Conv = old.Conv };
        }
        if (_snapGdn is { } cur && _snapCapacity >= rows) return cur;
        if (_spvDir is null) throw new NotSupportedException("No SPIR-V directory: row snapshots are unavailable.");
        FlushPendingRestore();   // the pending copies read the buffers about to be replaced
        _snapGdn?.Dispose();
        _snapGdn = null;
        // #2239 V3b: mirror the arm the decode scan runs (row-split at d_state 128), as the hybrid host does since #1220. The default LDS-fused twin
        // differs from the row-split decode scan by re-association ULPs, so every verify left a GDN state that 1-row decode would not have produced.
        _snapKernel ??= CreateSnapKernel();
        var gdn = _defaultState.Gdn;
        int layers = gdn.NumGdnLayers;
        long sb = (long)gdn.GdnStateElements * sizeof(float), cb = (long)gdn.ConvStateElements * sizeof(float);
        var g = new VulkanDevice.Buffer[layers];
        var c = new VulkanDevice.Buffer[layers];
        for (int l = 0; l < layers; l++)
        {
            g[l] = _device.AllocateDeviceLocal(Math.Max(rows * sb, 4));
            c[l] = _device.AllocateDeviceLocal(Math.Max(rows * cb, 4));
        }
        _snapGdn = new Q4GdnRowSnapshots { Kernel = _snapKernel, Gdn = g, Conv = c };
        _snapCapacity = rows;
        _snapKernel.InvalidateDescriptorCache();   // freed handles can be recycled into the new buffers
        _core.Q4InvalidateCaches();
        return _snapGdn;
    }

    /// <summary>
    /// The read-only verify's record for at least <paramref name="rows"/> rows (#2291), allocated on first use and grown (never shrunk). Flushes a pending commit first
    /// (it reads the buffers about to be replaced) and drops the descriptor caches (freed handles can be recycled into the new buffers).
    /// </summary>
    private Q4GdnReplayRecord EnsureReplayRecord(int rows)
    {
        if (_replay is { } cur && cur.Capacity >= rows) return cur;
        FlushPendingRestore();
        _replay?.Dispose();
        _replay = null;
        _replay = _core.Q4CreateReplayRecord(_device, _defaultState.Gdn.NumGdnLayers, rows);
        _core.Q4InvalidateCaches();
        return _replay;
    }

    /// <summary>Test seam (mutants, #2291): a deliberately wrong commit; <see cref="CommitMutant.None"/> in production.</summary>
    internal enum CommitMutant { None, SkipLastAccepted, ReplayRejected, ConvFromWrongRow, VerifyWritesState }

    /// <summary>Test seam: see <see cref="CommitMutant"/>.</summary>
    internal CommitMutant MutantCommit
    {
        get => _mutantCommit;
        set { _mutantCommit = value; _core.Q4MutantVerifyWritesState = value == CommitMutant.VerifyWritesState; }   // the verify scan's write_state stuck on
    }

    private CommitMutant _mutantCommit;


    // ───────────────────────────── head graph ─────────────────────────────

    /// <summary>
    /// Front of <paramref name="n"/> head cells: <c>R' = eh_proj([enorm(embed(token)) ; hnorm(R_in)])</c> per stream, as
    /// <c>EhEmb x e</c> broadcast over the streams plus <c>EhHid x hnorm(R_in[s])</c>. <paramref name="rIn"/> and <paramref name="rOut"/> are
    /// <c>[n, hc * hidden]</c> device rows and must be distinct.
    /// </summary>
    private void RecordMtpFront(nint cmd, MtpHead h, ReadOnlySpan<int> tokens, VulkanDevice.Buffer rIn, VulkanDevice.Buffer rOut, int n, bool absorbStage = false)
    {
        int S = _streams, H = _hidden, row = S * H;
        var st = _core.Q4State;
        var k = _core.Q4Kernels;
        void Barrier() => KernelSupport.ComputeTransferFullBarrier(cmd);

        RecordEmbedding(cmd, tokens, absorbStage);
        Barrier();
        k.RmsNorm.Record(cmd, st.HiddenState, h.Enorm, h.E, rowCount: n, n: H, eps: _eps);
        VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, rIn, h.HN, 0, 0, (ulong)((long)n * row * 4));
        Barrier();
        if (MtpHnormPerStream) _groupRms.Record(cmd, h.HN, h.Hnorm, n, S, H, _eps);
        else k.RmsNorm.Record(cmd, h.HN, h.Hnorm, h.HN, rowCount: n, n: row, eps: _eps);
        Barrier();
        _core.Q4RecordMatmul(cmd, h.EhEmb, h.EhEmbQt, h.E, h.A, outputDim: H, inputDim: H, seqLen: n);
        _core.Q4RecordMatmul(cmd, h.EhHid, h.EhHidQt, h.HN, h.B, outputDim: H, inputDim: H, seqLen: n * S);
        Barrier();
        _gr.RecordBroadcast(cmd, rOut, h.A, n, S, H);
        Barrier();
        k.Add.Record(cmd, rOut, h.B, rOut, n * row);
        Barrier();
    }

    /// <summary>
    /// #2239 V3b: the draft steps' LM head (the trunk's Q8_0 output matrix, 515 MiB on Qwen4-35B-A3B, ~2.45 ms of a ~3.3 ms draft step, bandwidth bound) can
    /// read a re-quantised copy instead: <c>q4_k</c> / <c>q5_0</c> / <c>q5_1</c>. Drafts only: the verify rows keep the original matrix, so emitted tokens
    /// are unchanged (greedy) or exactly distributed (sampled); only acceptance can move. Costs the copy's device bytes. Empty / <c>off</c> (default) = the
    /// trunk's matrix. Env <c>DOTLLM_VK_Q4E_MTP_DRAFT_LMHEAD</c>.
    /// </summary>
    public static string DraftLmHeadMode { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_MTP_DRAFT_LMHEAD") ?? "";

    private readonly Dictionary<QuantizationType, (VulkanDevice.Buffer W, QuantizationType Qt, long Bytes)> _draftLm = new();
    private string? _draftModeRaw;   // the DraftLmHeadMode string _draftModeWant was parsed from
    private QuantizationType? _draftModeWant;

    /// <summary>Device bytes of the draft LM-head copies built so far (0 when none).</summary>
    public long DraftLmHeadBytes => _draftLm.Values.Sum(v => v.Bytes);

    /// <summary>The draft LM head for the current <see cref="DraftLmHeadMode"/> (built on first use), or null to use the trunk's.</summary>
    private (VulkanDevice.Buffer W, QuantizationType Qt)? DraftLmHead()
    {
        string raw = DraftLmHeadMode;
        if (!ReferenceEquals(raw, _draftModeRaw))   // parse once per assigned mode string, not per draft step
        {
            string mode = raw.Trim().ToLowerInvariant();
            _draftModeWant = mode switch { "q4_k" => QuantizationType.Q4_K, "q5_0" => QuantizationType.Q5_0, "q5_1" => QuantizationType.Q5_1, _ => null };   // the host quantiser's targets
            _draftModeRaw = raw;
        }
        QuantizationType? want = _draftModeWant;
        if (want is null) return null;
        if (_draftLm.TryGetValue(want.Value, out var have)) return (have.W, have.Qt);
        var desc = _gguf.TensorsByName[Qwen4ExpTensors.Output];
        int k = desc.Shape[0], m = desc.Shape[1];
        if (k % (want == QuantizationType.Q4_K ? 256 : 32) != 0) return null;
        nint src = _gguf.TensorDataPointer(desc);
        QuantizationType sq = desc.QuantizationType, dq = want.Value;
        long srcRow = Dequantize.RowByteSize(k, sq), dstRow = Dequantize.RowByteSize(k, dq);
        nint mem = (nint)NativeMemory.AlignedAlloc((nuint)(dstRow * m), 64);
        try
        {
            const int Chunk = 1024;
            Parallel.For(0, (m + Chunk - 1) / Chunk, () => new float[k], (c, _, buf) =>
            {
                for (int r = c * Chunk, end = Math.Min(m, r + Chunk); r < end; r++)
                {
                    Dequantize.ToFloat32(src + (nint)(r * srcRow), k, sq, buf);
                    Quantize.FromFloat32(buf, k, dq, new Span<byte>((void*)(mem + (nint)(r * dstRow)), (int)dstRow));
                }
                return buf;
            }, _ => { });
            using var staging = VulkanStagingBuffer.Create(_device, 64L << 20);
            var w = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(_device, staging, mem, dq, m, k, false, out var qt, out long bytes);
            _draftLm[dq] = (w, qt, bytes);
            return (w, qt);
        }
        finally { NativeMemory.AlignedFree((void*)mem); }
    }

    /// <summary>One head draft step at <paramref name="position"/>; returns the argmax token, and the logits when <paramref name="logits"/> is given.</summary>
    private int RunDraftStep(VulkanQwen4ExpMtpState st, int tokenId, int position, Span<float> logits)
    {
        long td0 = System.Diagnostics.Stopwatch.GetTimestamp();
        var h = _mtp ?? throw new NotSupportedException("No MTP head is attached (SupportsMtp=false).");
        if (position < 1)
            throw new ArgumentOutOfRangeException(nameof(position), "An MTP cell pairs a token with the residual of the position before it: position must be >= 1.");
        if ((uint)tokenId >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(tokenId));
        int cell = position - 1;
        if (cell > st.Kv.CurrentLength)
            throw new InvalidOperationException($"MTP draft step at position {position} but the head holds {st.Kv.CurrentLength} cells (needs {cell}).");
        if (st.CurrentLength > position) st.Rollback(position);   // a smaller position discards the speculative steps beyond it

        int S = _streams, H = _hidden;
        ulong rowBytes = (ulong)((long)S * H * 4);
        Span<int> tok = [tokenId];
        Span<int> cpos = [cell];
        h.Core.Q4UploadPositions(cpos);
        var hst = h.Core.Q4State;
        var tst = _core.Q4State;
        var submit = _core.Q4Submit;
        submit.Begin();
        nint cmd = submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmd);
        void Barrier() => KernelSupport.ComputeTransferFullBarrier(cmd);

        int skip = MtpDraftSkipMask;
        st.RecordSeed(cmd);
        if ((skip & 8) == 0) RecordMtpFront(cmd, h, tok, st.Pending, h.RWork, 1);

        if ((skip & 16) == 0) RecordGrRead(cmd, h.AttnGr, h.RWork, hst.NormOutput, 1, inject: true);
        if ((skip & 4) == 0) h.Core.Q4RecordAttention(cmd, h.AttnLayer, 1, cpos, st.Kv);
        Barrier();
        if ((skip & 16) == 0) _gr.RecordWrite(cmd, h.RWork, hst.NormOutput, _gains, 1, S, H);
        Barrier();

        if ((skip & 16) == 0) RecordGrRead(cmd, h.FfnGr, h.RWork, hst.NormOutput, 1, inject: true);
        VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, hst.NormOutput, hst.MoeSharedInput, 0, 0, (ulong)H * 4);
        Barrier();
        if ((skip & 1) == 0) h.Core.Q4RecordMoe(cmd, h.Moe, 1);
        Barrier();
        if ((skip & 16) == 0) _gr.RecordWrite(cmd, h.RWork, hst.NormOutput, _gains, 1, S, H);
        Barrier();

        VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, h.RWork, st.Pending, 0, 0, rowBytes);   // the next draft step's input (before the head mixer)
        Barrier();
        if ((skip & 16) == 0) RecordGrRead(cmd, h.HeadGr, h.RWork, tst.NormOutput, 1, inject: false);
        var w0 = _core.Q4Weights;
        var sub = logits.IsEmpty && Edge0DraftVocabEnabled ? h.DraftVocab : null;   // the full row is wanted (ForwardMtp) -> no subset
        bool subset = false;
        bool devArg = false;
        if ((skip & 2) == 0)
        {
            if (sub is not null)
                subset = _core.Q4TryRecordMatmulRows(cmd, w0.OutputWeight, tst.NormOutput, sub.Logits, sub.IdsBuffer,
                    m: sub.Ids.Length, k: w0.OutputInputDim, weightRows: w0.OutputOutputDim);
            if (!subset || DraftVocabAudit)
            {
                if (subset) KernelSupport.ComputeToComputeBarrier(cmd);
                var dl = DraftLmHead();
                _core.Q4RecordMatmul(cmd, dl?.W ?? w0.OutputWeight, dl?.Qt ?? w0.OutputDeviceQuantType, tst.NormOutput, tst.Logits,
                    outputDim: w0.OutputOutputDim, inputDim: w0.OutputInputDim, seqLen: 1);
                // #2239 V3b: an arg-max draft step reads back one id, not the vocabulary row.
                if (!subset && logits.IsEmpty && DeviceArgMax && EnsureArgMax() is { } am)
                {
                    KernelSupport.ComputeToComputeBarrier(cmd);
                    am.Record(cmd, tst.Logits, _argIds!, 1, _vocab, _vocab);
                    devArg = true;
                }
            }
        }
        KernelSupport.ComputeToHostBarrier(cmd);
        long tSub = System.Diagnostics.Stopwatch.GetTimestamp();
        submit.SubmitAndWait();
        long tDl = System.Diagnostics.Stopwatch.GetTimestamp();
        st.MarkCovered(position);
        DraftSteps++;

        int top;
        if (subset)
        {
            SubsetDraftSteps++;
            _device.Download(sub!.Logits, sub.Host);
            top = Edge0DraftVocabHead.ArgMax(sub.Host, sub.Ids);
            if (DraftVocabAudit)
            {
                _mtpLogits ??= new float[_vocab];
                _device.Download(tst.Logits, _mtpLogits);
                int fullTop = TensorPrimitives.IndexOfMax((ReadOnlySpan<float>)_mtpLogits);
                AuditSteps++;
                if (fullTop == top) AuditAgree++;
                else if (Array.IndexOf(sub.Ids, fullTop) < 0) AuditFullTopOutsideSubset++;
                else AuditDisagreeInside++;   // the full argmax IS in the subset yet the subset argmax differs: a bug (or an exact tie)
            }
        }
        else if (devArg)
        {
            Span<int> one = stackalloc int[1];
            DownloadIds(one);
            top = one[0];
        }
        else
        {
            _mtpLogits ??= new float[_vocab];
            _device.Download(tst.Logits, _mtpLogits);
            if (!logits.IsEmpty) _mtpLogits.AsSpan().CopyTo(logits);
            top = TensorPrimitives.IndexOfMax((ReadOnlySpan<float>)_mtpLogits);
        }
        long tPf = System.Diagnostics.Stopwatch.GetTimestamp();
        _dRecTicks += tSub - td0;
        _dSubTicks += tDl - tSub;
        _dDlTicks += tPf - tDl;
        _draftTicks += tPf - td0;

        // #822: the verify forward will be [last token, d1 .. dK]; its n-gram table rows depend only on those ids, and the prefix known so far
        // is enough to start paging them in while the remaining draft steps run (a later call wins; an abandoned request is harmless).
        if (_ple is not null && NgramPrefetch && _defaultState.PleOnDevice != true)   // #2239: a device-PLE sequence never touches the host table
        {
            if (st.Run.Count == 0 || position != st.RunNextPosition) { st.Run.Clear(); st.RunStart = position; }
            st.Run.Add(tokenId);
            st.RunNextPosition = position + 1;
            if (_defaultState.Length == st.RunStart)
            {
                st.Run.Add(top);
                _ple.BeginPrefetch(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(st.Run), _defaultState.Ple!);
                st.Run.RemoveAt(st.Run.Count - 1);
            }
        }
        long tEnd = System.Diagnostics.Stopwatch.GetTimestamp();
        _dPfTicks += tEnd - tPf;
        return top;
    }

    /// <inheritdoc/>
    public ITensor ForwardMtp(IMtpState state, int tokenId, int position)
    {
        var st = RequireMtpState(state) ?? throw new ArgumentNullException(nameof(state));
        var result = UnmanagedTensor.Allocate(new TensorShape(1, _vocab), DType.Float32, deviceId: -1);
        try
        {
            RunDraftStep(st, tokenId, position, new Span<float>((void*)result.DataPointer, _vocab));
            return result;
        }
        catch { result.Dispose(); throw; }
    }

    /// <inheritdoc/>
    public bool SupportsMtpArgMax => _mtp is not null;

    /// <inheritdoc/>
    public int ForwardMtpArgMax(IMtpState state, int tokenId, int position)
    {
        var st = RequireMtpState(state) ?? throw new ArgumentNullException(nameof(state));
        return RunDraftStep(st, tokenId, position, default);
    }

    /// <summary>
    /// Feeds a trunk batch to the head after the trunk forward: keeps the last trunk residual rows for seeding, then writes the K/V cells of
    /// every pair <c>(R_{p-1}, token_p)</c> (K/V only: an absorbed cell's own output is discarded, so its MoE and mixer are never run) and
    /// queues the seed from the batch's last row. Reads the residual rows the forward left in <c>_res</c>.
    /// </summary>
    private void AbsorbBatch(VulkanQwen4ExpMtpState mtp, ReadOnlySpan<int> tokenIds, int firstPosition)
    {
        var h = _mtp!;
        int T = tokenIds.Length, S = _streams, H = _hidden;
        mtp.BeginAbsorb(firstPosition, T);
        ulong rowBytes = (ulong)((long)S * H * 4);
        int skip = firstPosition == 0 ? 1 : 0;   // token 0 has no preceding residual and owns no cell
        int cap = Math.Min(T, VulkanQwen4ExpMtpState.CaptureRows);
        var hst = h.Core.Q4State;
        var submit = _core.Q4Submit;
        bool pre = true;
        int[] cposBuf = new int[AbsorbChunk];

        void Preamble(nint cmd)
        {
            mtp.RecordSeed(cmd);   // resolve the queued seed (old captured rows -> pending/carry) before the rows are overwritten
            VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, mtp.Captured, (ulong)(T - cap) * rowBytes, 0, (ulong)cap * rowBytes);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            mtp.CapturedFirst = T - cap;
            mtp.CapturedTotal = T;
            pre = false;
        }

        for (int c0 = skip; c0 < T; c0 += AbsorbChunk)
        {
            int m = Math.Min(AbsorbChunk, T - c0);
            Span<int> cpos = cposBuf.AsSpan(0, m);
            for (int i = 0; i < m; i++) cpos[i] = firstPosition + c0 - 1 + i;   // the cell of token j sits at position firstPosition + j - 1
            h.Core.Q4UploadPositions(cpos);
            submit.Begin();
            nint cmd = submit.CommandBuffer;
            KernelSupport.HostToComputeBarrier(cmd);
            if (pre) Preamble(cmd);
            if (c0 == 0)
            {
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, mtp.Carry, h.Pair, 0, 0, rowBytes);
                if (m > 1) VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, h.Pair, 0, rowBytes, (ulong)(m - 1) * rowBytes);
            }
            else
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, h.Pair, (ulong)(c0 - 1) * rowBytes, 0, (ulong)m * rowBytes);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            RecordMtpFront(cmd, h, tokenIds.Slice(c0, m), h.Pair, h.RFront, m);
            RecordGrRead(cmd, h.AttnGr, h.RFront, hst.NormOutput, m, inject: false);
            h.Core.Q4RecordAttention(cmd, h.AttnLayer, m, cpos, mtp.Kv);
            KernelSupport.ComputeToHostBarrier(cmd);
            submit.SubmitAndWait();
            AbsorbedCells += m;
        }
        if (pre)
        {
            submit.Begin();
            nint cmd = submit.CommandBuffer;
            KernelSupport.HostToComputeBarrier(cmd);
            Preamble(cmd);
            KernelSupport.ComputeToHostBarrier(cmd);
            submit.SubmitAndWait();
        }
        mtp.SetCovered(firstPosition + T);
        mtp.SeedFromCapturedRow(T - 1);
    }

    /// <summary>
    /// #2239 V3b: record the MTP absorb of a short forward (decode, verify) INTO the forward's last command buffer instead of a submission of its own after
    /// it: the same commands in the same queue order (so the same bits), one submit + fence wait and the host idle gap between the two fewer per round.
    /// On by default; <c>DOTLLM_VK_Q4E_MTP_FOLD_ABSORB=0</c> (or setting this) restores the separate submission.
    /// </summary>
    public static bool FoldAbsorb { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_MTP_FOLD_ABSORB") != "0";

    /// <summary>Test hook: absorbs recorded into the forward's own command buffer.</summary>
    internal long FoldedAbsorbs { get; private set; }

    /// <summary>Whether the absorb of a <paramref name="T"/>-row forward can be folded into that forward's last command buffer.</summary>
    /// <remarks>Not for the stand-in head: its core is the trunk's, so the head positions upload would overwrite the trunk's before the trunk ran.</remarks>
    private bool CanFoldAbsorb(int T) => FoldAbsorb && _hostEmbedding && _mtp is { SharedWithTrunk: false } && T <= AbsorbChunk;

    /// <summary>
    /// Records <see cref="AbsorbBatch"/>'s commands (one chunk) into <paramref name="cmd"/>, which must come after every command of the trunk forward that
    /// writes <c>_res</c>. Returns the cell count to pass to <see cref="FinishFoldedAbsorb"/> once the buffer has been submitted and waited for.
    /// </summary>
    private int RecordFoldedAbsorb(nint cmd, VulkanQwen4ExpMtpState mtp, ReadOnlySpan<int> tokenIds, int firstPosition)
    {
        var h = _mtp!;
        int T = tokenIds.Length, S = _streams, H = _hidden;
        mtp.BeginAbsorb(firstPosition, T);
        ulong rowBytes = (ulong)((long)S * H * 4);
        int skip = firstPosition == 0 ? 1 : 0;
        int cap = Math.Min(T, VulkanQwen4ExpMtpState.CaptureRows);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        mtp.RecordSeed(cmd);
        VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, mtp.Captured, (ulong)(T - cap) * rowBytes, 0, (ulong)cap * rowBytes);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        mtp.CapturedFirst = T - cap;
        mtp.CapturedTotal = T;
        int m = T - skip;
        if (m > 0)
        {
            Span<int> cpos = stackalloc int[m];
            for (int i = 0; i < m; i++) cpos[i] = firstPosition + skip - 1 + i;
            h.Core.Q4UploadPositions(cpos);
            var hst = h.Core.Q4State;
            if (skip == 0)
            {
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, mtp.Carry, h.Pair, 0, 0, rowBytes);
                if (m > 1) VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, h.Pair, 0, rowBytes, (ulong)(m - 1) * rowBytes);
            }
            else
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, h.Pair, 0, 0, (ulong)m * rowBytes);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            RecordMtpFront(cmd, h, tokenIds.Slice(skip, m), h.Pair, h.RFront, m, absorbStage: true);
            RecordGrRead(cmd, h.AttnGr, h.RFront, hst.NormOutput, m, inject: false);
            h.Core.Q4RecordAttention(cmd, h.AttnLayer, m, cpos, mtp.Kv);
        }
        FoldedAbsorbs++;
        return m;
    }

    /// <summary>Host-side tail of a folded absorb (after the submission ran): coverage, counters and the lazy seed from the batch's last row.</summary>
    private void FinishFoldedAbsorb(VulkanQwen4ExpMtpState mtp, int T, int firstPosition, int cells)
    {
        AbsorbedCells += cells;
        mtp.SetCovered(firstPosition + T);
        mtp.SeedFromCapturedRow(T - 1);
    }

    // ───────────────────────────── diagnostics ─────────────────────────────

    /// <summary>
    /// Go/no-go diagnostic for the Vulkan MTP head (#820): wall ms of one draft-step proxy. The head block is a QSA + 512-expert MoE block
    /// on the gated residual plus a head mixer and the trunk's LM head; the trunk's FIRST QSA layer has exactly that geometry, so one
    /// 1-row recording of <c>GR-read, QSA, GR-write, GR-read, MoE, GR-write, head mixer, LM head</c> (one command buffer, one submit, logits
    /// downloaded and arg-maxed on the host) measures the draft step without the head weights. Omitted: <c>eh_proj</c> (a ~52 MB Q8_0 GEMV)
    /// and the head's Q8_0 expert banks (trunk banks are Q4_K).
    /// </summary>
    /// <param name="state">A state that has just run a forward (its last residual row seeds the proxy; its KV is read, not advanced).</param>
    /// <param name="reps">Steps to time.</param>
    /// <returns>Per-step wall ms.</returns>
    public double[] ProbeDraftStepMs(VulkanQwen4ExpSequenceState state, int reps)
    {
        int fq = -1;
        for (int il = 0; il < Config.NumLayers; il++)
            if (Config.HybridLayout!.LayerKind[il] != HybridLayerKind.GatedDeltaNet) { fq = il; break; }
        if (fq < 0) throw new InvalidOperationException("No QSA layer.");
        var kv = state.OwnKv;
        if (kv.Storage != VulkanKvStorage.F32) throw new NotSupportedException($"The draft-step probe attends densely and needs an F32 KV cache, but this model's K/V is {kv.Storage}: configure it as F32 with ConfigureKvStorage(VulkanKvStorage.F32) right after the load, or set DOTLLM_VK_QWEN4EXP_KV=f32 for a model that is not configured (F16 is the default since #2239 P1).");
        var st = _core.Q4State;
        int S = _streams, H = _hidden;
        int pos = state.Length;
        Span<int> positions = [pos];
        var submit = _core.Q4Submit;
        var w0 = _core.Q4Weights;
        var times = new double[reps];
        float[] logits = new float[_vocab];
        for (int r = 0; r < reps; r++)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            if (kv.CurrentLength > pos) kv.Rollback(pos);
            _core.Q4UploadPositions(positions);
            submit.Begin();
            nint cmd = submit.CommandBuffer;
            KernelSupport.HostToComputeBarrier(cmd);
            void Barrier() => KernelSupport.ComputeTransferFullBarrier(cmd);
            VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, _headRes, (ulong)(((long)Math.Min(pos, _scratchCapacity) - 1) * S * H * 4), 0, (ulong)((long)S * H * 4));
            Barrier();
            RecordGrRead(cmd, _attnGr[fq], _headRes, st.NormOutput, 1, inject: true);
            _core.Q4RecordAttention(cmd, fq, 1, positions, kv);
            Barrier();
            _gr.RecordWrite(cmd, _headRes, st.NormOutput, _gains, 1, S, H);
            Barrier();
            RecordGrRead(cmd, _ffnGr[fq], _headRes, st.NormOutput, 1, inject: true);
            VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, st.NormOutput, st.MoeSharedInput, 0, 0, (ulong)H * 4);
            Barrier();
            _core.Q4RecordMoe(cmd, _moe[fq], 1);
            Barrier();
            _gr.RecordWrite(cmd, _headRes, st.NormOutput, _gains, 1, S, H);
            Barrier();
            RecordGrRead(cmd, _headGr, _headRes, st.NormOutput, 1, inject: false);
            _core.Q4RecordMatmul(cmd, w0.OutputWeight, w0.OutputDeviceQuantType, st.NormOutput, st.Logits,
                outputDim: w0.OutputOutputDim, inputDim: w0.OutputInputDim, seqLen: 1);
            KernelSupport.ComputeToHostBarrier(cmd);
            submit.SubmitAndWait();
            _device.Download(st.Logits, logits.AsSpan());
            int top = TensorPrimitives.IndexOfMax((ReadOnlySpan<float>)logits);
            if (top < 0) throw new InvalidOperationException();
            times[r] = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }
        if (kv.CurrentLength > pos) kv.Rollback(pos);
        return times;
    }
}
