using System.Numerics.Tensors;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Qwen4-Exp MTP (multi-token prediction) draft head on CUDA (issue #2185), the analogue of the CPU oracle (<c>Qwen4ExpTransformerModel.Mtp.cs</c>) and the Vulkan host.
/// </summary>
/// <remarks>
/// <para><b>The head</b> is one QSA + 512-expert MoE block on the 4-stream gated residual (<c>blk.{NumLayers}.*</c> of the separate <c>mtp-*.gguf</c>), fed by the trunk's
/// residual of the previous position and the next token: <c>R' = eh_proj([enorm(embed(t)) ; hnorm(R_s)])</c> per stream, GR-read, QSA over the head's own dense K/V cells
/// (no indexer), GR-write, GR-read, MoE, GR-write, head mixer, the trunk's LM head. It is an extra <see cref="DeviceLayer"/> of THIS instance (one context, stream and
/// cuBLAS handle): every trunk helper that takes a residual pointer (<c>Q4GrReadFrom</c>, <c>LaunchQ4eWrite</c>, <c>ForwardMoeBody</c>, <c>GemmLmHead</c>) runs it unchanged.</para>
/// <para><b>Absorb</b> runs per chunk inside <see cref="ForwardQwen4Exp"/>: the chunk's residual rows are the only copy of the trunk residual (the next chunk overwrites them), so
/// each chunk keeps its captured rows, writes the K/V cells of the pairs <c>(R_{p-1}, token_p)</c> (K/V only: an absorbed cell's own output is discarded) and hands its last row on as
/// the next chunk's carry.</para>
/// <para><b>Rollback.</b> The speculative decoder checkpoints the recurrent state before a verify forward (<see cref="CheckpointRecurrentState"/>: GDN, each indexer's partial
/// block and count, the n-gram state) and, after a partial rejection, restores it and re-forwards the accepted prefix WITHOUT the head state (the head already absorbed those rows).</para>
/// <para><b>Precision.</b> The head's residual rows (pending, carry, captured, working) are BF16 like the trunk's; its K/V cells are F16; the eh_proj / projection scratch is the
/// trunk's per-chunk F16 scratch. Nothing is stored in F32 except the reference arm.</para>
/// </remarks>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel : IMtpHeadAttachable
{
    /// <summary>Env var placing the head's routed experts: <c>auto</c> (default: the device when they fit next to the trunk, else the CPU leg), <c>gpu</c> or <c>cpu</c>.</summary>
    public const string MtpHeadExpertsEnvVar = "DOTLLM_MTP_HEAD_EXPERTS";

    private MtpHeadDevice? _mtp;
    private CudaQwen4ExpMtpState? _fwdMtp;
    private CudaArgMaxF32? _mtpArgMax;
    private bool _mtpArgMaxProbed;

    /// <summary>Test seam: the head's <c>hnorm</c> convention. True (default): each residual stream is normalised on its own; false: one RMS over all streams (a deliberately wrong behaviour mutant for the GPU tests, it is the CPU oracle's <c>DOTLLM_MTP_HNORM=joint</c>).</summary>
    internal bool MtpHnormPerStream { get; set; } = Environment.GetEnvironmentVariable(Qwen4ExpTransformerModel.HnormEnvVar) != "joint";

    /// <summary>Test seam (mutant): pairs each head cell with the residual of the SAME row instead of the previous one.</summary>
    internal bool MtpPairSameRow { get; set; }

    /// <summary>Test seam (mutant): the chunk's last row is not handed on as the next chunk's carry (the first cell of every later chunk pairs with a stale row).</summary>
    internal bool MtpSkipChunkCarry { get; set; }

    /// <summary>Test seam (mutant): <see cref="RestoreRecurrentState"/> restores nothing, so a rejected verify leaves the recurrent state advanced past the committed text.</summary>
    internal bool MtpSkipRestore { get; set; }

    /// <summary>Test seam (mutants, #2290): one component of the checkpoint restore dropped (default none).</summary>
    internal enum CheckpointMutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>The Gated-DeltaNet recurrent state is not restored (the conv windows are).</summary>
        SkipGdnState,
        /// <summary>The Gated-DeltaNet conv windows are not restored (the recurrent state is).</summary>
        SkipConv,
        /// <summary>The indexers' partial-block tails are not restored.</summary>
        SkipIndexerTail,
        /// <summary>The indexers' token counts are not restored.</summary>
        SkipIndexerCount,
        /// <summary>The n-gram hash window / conv history is not restored.</summary>
        SkipPle,
    }

    /// <summary>Test seam (mutants, #2290): the restore defect to apply.</summary>
    internal CheckpointMutant CheckpointMutation { get; set; }

    /// <summary>Test seam (mutant, #2290): a forward over more than one row ignores the adapter (it is applied on single-row forwards only).</summary>
    internal bool AdapterOnSingleRowOnlyMutant { get; set; }

    /// <summary>Test seam (mutant): every <see cref="CudaQwen4ExpMtpState.SeedFromCapturedRow"/> picks the row this many rows off (clamped to the captured rows).</summary>
    internal int MtpSeedRowShift { get; set; }

    /// <summary>Path-proof counters (tests): draft steps, absorbed cells, verify forwards that carried a head state.</summary>
    internal long MtpDraftSteps, MtpAbsorbedCells, MtpAbsorbedChunks;

    /// <summary>True when the head's routed experts run on the CPU leg (they did not fit next to the trunk, or <see cref="MtpHeadExpertsEnvVar"/> said so).</summary>
    public bool MtpHeadExpertsOnCpu => _mtp?.ExpertsOnHost ?? false;

    /// <summary>Where the head's routed experts went and what it cost, for logs and tests; null without a head.</summary>
    public string? MtpHeadSummary => _mtp?.Summary;

    internal sealed class MtpHeadDevice : IDisposable
    {
        public required DeviceLayer Layer;
        public required Q4GrWeights AttnGr, FfnGr, HeadGr;
        public required nint EhProj; public QuantizationType EhQt;
        public required nint Enorm, Hnorm;
        public required List<nint> Allocs;
        public required List<nint> Owned;
        public GgufFile? OwnedFile;
        public bool ExpertsOnHost;
        public string Summary = "";
        public long DeviceBytes;
        // Head working scratch, grown on demand (Q4Ensure).
        public nint Res, Pair;
        public long ResBytes, PairBytes;
        /// <summary>The eh_proj input, a view into the stage arena (#2349).</summary>
        public nint Cat;

        public void Dispose()
        {
            foreach (nint p in Allocs) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
            Allocs.Clear();
            foreach (nint p in new[] { Res, Pair }) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
            Res = Pair = Cat = 0;
            foreach (nint p in Owned) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p);
            Owned.Clear();
            OwnedFile?.Dispose();
            OwnedFile = null;
        }
    }

    /// <summary>The element size of the 4-stream residual (BF16 compact, F32 reference).</summary>
    internal int Q4ResidualBytesPerElement => _q4!.ResidualBytesPerElement;

    // ───────────────────────────── attach ─────────────────────────────

    /// <inheritdoc/>
    public bool HasMtpHead => _mtp is not null;

    private int _mtpWindowTruncationLogged;

    /// <inheritdoc/>
    public bool CanAttachMtpHead => _edge0 is null && _q4 is not null && _kernels.HasQwen4ExpMtp;

    /// <inheritdoc/>
    public void AttachMtpHead(string path)
    {
        var file = GgufFile.Open(path);
        try { AttachMtpHead(file, ownsFile: true); }
        catch { file.Dispose(); throw; }
    }

    /// <summary>
    /// Attaches the MTP head found in <paramref name="headFile"/> (the <c>blk.{NumLayers}.*</c> QSA + MoE block, its <c>nextn.*</c> tensors and head mixer) and uploads it
    /// to the device. Embedding and LM head are the trunk's. The routed experts go to the device when they fit next to the trunk (admitted against free memory, never
    /// spilled), otherwise to the CPU leg of this model when it has one (<c>--cpu-moe</c> / <c>--n-cpu-moe</c> / auto offload); with neither the attach is refused.
    /// </summary>
    /// <param name="headFile">An opened GGUF carrying the head; must outlive the model unless <paramref name="ownsFile"/>.</param>
    /// <param name="ownsFile">Dispose <paramref name="headFile"/> with the model.</param>
    public void AttachMtpHead(GgufFile headFile, bool ownsFile = false)
    {
        ArgumentNullException.ThrowIfNull(headFile);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_edge0 is not null) throw new NotSupportedException(Edge0MtpRefusal);
        if (_q4 is null) throw new NotSupportedException("An MTP head attaches to a qwen4exp trunk only.");
        if (!_kernels.HasQwen4ExpMtp)
            throw new NotSupportedException("Qwen4Exp CUDA MTP: qwen4exp.ptx lacks the MTP head kernels (stale build); rebuild native/ptx with native/build.ps1.");
        if (_mtp is not null) throw new InvalidOperationException("An MTP head is already attached.");
        _context.MakeCurrent();
        var tensors = headFile.TensorsByName;
        var cfg = Qwen4ExpTensors.HeadConfig(Config, tensors);   // #1529: the head carries its own expert count
        var problems = Qwen4ExpTensors.FindProblems(tensors, cfg, includeTrunk: false, includeMtp: true);
        if (problems.Count > 0)
            throw new InvalidDataException("qwen4exp MTP head tensor table does not match the contract: " +
                                           string.Join("; ", problems.Take(8)) + (problems.Count > 8 ? $"; (+{problems.Count - 8} more)" : ""));

        var q4 = _q4;
        int il = Config.NumLayers, H = Config.HiddenSize, S = q4.Streams, hcDim = S * H;
        string b = $"blk.{il}", n = b + ".nextn.";
        int nKv = tensors[b + ".attn_k.weight"].Shape[1] / Config.HeadDim;
        if (nKv != Config.NumKvHeads)
            throw new NotSupportedException($"Qwen4Exp CUDA MTP: the head has {nKv} KV heads, the trunk {Config.NumKvHeads}.");
        var eh = tensors[n + "eh_proj.weight"];
        if (eh.Shape[0] != 2 * H || eh.Shape[1] != H)
            throw new InvalidDataException($"nextn.eh_proj is [{eh.Shape[0]}, {eh.Shape[1]}]; expected [{2 * H}, {H}].");

        // ── placement: bytes the head adds on the device, with and without its routed experts ──
        long routed = 0, dense = 0;
        foreach (var kv in tensors)
        {
            if (kv.Key is Qwen4ExpTensors.TokenEmbd or Qwen4ExpTensors.Output) continue;   // the trunk's embedding / LM head are used
            long bytes = Dequantize.RowByteSize(kv.Value.Shape[0], kv.Value.QuantizationType) * (kv.Value.Shape.ElementCount / kv.Value.Shape[0]);
            if (kv.Key.Contains("_exps.", StringComparison.Ordinal)) routed += bytes;
            else if (kv.Key.EndsWith("ffn_gate_inp.weight", StringComparison.Ordinal)) dense += kv.Value.Shape.ElementCount * sizeof(float);   // the router is F32 on the device
            else dense += bytes;
        }
        long scratch = 32L << 20;   // head working rows + the first K/V cells of a state
        string mode = (Environment.GetEnvironmentVariable(MtpHeadExpertsEnvVar) ?? "auto").Trim().ToLowerInvariant();
        bool host;
        switch (mode)
        {
            case "gpu": host = false; break;
            case "cpu": host = true; break;
            case "auto":
                CudaDriverApi.cuMemGetInfo_v2(out nuint free, out _).ThrowOnError();
                host = _moeHostLeg is not null && !DeviceMemoryBudget.Fits((long)free, routed + dense + scratch, VramReserveBytes);
                break;
            default: throw new ArgumentException($"{MtpHeadExpertsEnvVar}='{mode}' is not one of auto, gpu, cpu.");
        }
        if (host && _moeHostLeg is null)
            throw new NotSupportedException("Qwen4Exp CUDA MTP: the head's routed experts were asked to run on the CPU, but this model has no CPU expert leg (load with --cpu-moe / --n-cpu-moe / --moe-offload auto).");
        long deviceBytes = dense + (host ? 0 : routed) + scratch;
        AdmitDeviceGrowth(deviceBytes, "Qwen4Exp MTP head" + (host ? " (routed experts on the CPU leg)" : ""));

        var dataBase = new GgufDataBase(headFile);
        var allocs = new List<nint>();
        var owned = new List<nint>();
        try
        {
            var attn = LoadFullAttnLayerDevice(b, dataBase, tensors, cfg, nKv, allocs);
            var moeHost = TransformerWeights.LoadDeepSeekMoeLayer(il, dataBase, tensors, cfg, owned, skipRoutedF32Only: true, skipSharedDequant: true);
            if (host)
                foreach (string p in new[] { "gate", "up", "down" })
                    if (tensors.TryGetValue($"{b}.ffn_{p}_exps.weight", out var t) && t.QuantizationType is QuantizationType.F32)
                        throw new NotSupportedException($"Qwen4Exp CUDA MTP: routed experts on the CPU leg need quantized banks; {b}.ffn_{p}_exps.weight is F32.");
            var moeDev = UploadMoeLayer(moeHost, H, allocs, uploadRouted: !host, sharedRaw: true);
            var layer = new DeviceLayer { Gdn = null, FullAttn = attn, Moe = moeDev, MoeHost = moeHost };
            var head = new MtpHeadDevice
            {
                Layer = layer,
                AttnGr = LoadQ4Gr(dataBase, tensors, allocs, hcDim, S, q4.LowRank, b + ".", "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"),
                FfnGr = LoadQ4Gr(dataBase, tensors, allocs, hcDim, S, q4.LowRank, b + ".", "hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight"),
                HeadGr = LoadQ4Gr(dataBase, tensors, allocs, hcDim, S, q4.LowRank, n, "hc_head_norm.weight", "hc_head_down.weight", "hc_head_up.weight", null),
                EhProj = UploadRawTensor(dataBase, eh, allocs), EhQt = eh.QuantizationType,
                Enorm = UploadF32Tensor(dataBase, tensors[n + "enorm.weight"], H, allocs),
                Hnorm = UploadF32Tensor(dataBase, tensors[n + "hnorm.weight"], hcDim, allocs),
                Allocs = allocs, Owned = owned, OwnedFile = ownsFile ? headFile : null,
                ExpertsOnHost = host, DeviceBytes = deviceBytes,
                Summary = $"MTP head: routed experts {routed / 1048576} MiB on the {(host ? "CPU leg (mmap'd file)" : "device")}, {dense / 1048576} MiB dense weights on the device ({mode}).",
            };
            _mtp = head;
            if (Environment.GetEnvironmentVariable("DOTLLM_Q4E_CUDA_VERBOSE") == "1") Console.Error.WriteLine("[dotLLM] " + head.Summary);
        }
        catch
        {
            foreach (nint p in allocs) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
            foreach (nint p in owned) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p);
            throw;
        }
    }

    private static Q4GrWeights LoadQ4Gr(GgufDataBase dataBase, IReadOnlyDictionary<string, GgufTensorDescriptor> tensors, List<nint> allocs, int hcDim, int streams, int lowRank,
        string prefix, string norm, string down, string up, string? inject)
    {
        var nd = tensors[prefix + norm]; var dd = tensors[prefix + down]; var ud = tensors[prefix + up];
        var w = new Q4GrWeights
        {
            Norm = UploadF32Tensor(dataBase, nd, hcDim, allocs),
            Down = UploadRawTensor(dataBase, dd, allocs), DownQt = dd.QuantizationType, DownIn = dd.Shape[0], DownOut = dd.Shape[1],
            Up = UploadRawTensor(dataBase, ud, allocs), UpQt = ud.QuantizationType, UpIn = ud.Shape[0], UpOut = ud.Shape[1],
        };
        if (w.DownIn != hcDim || w.DownOut != lowRank || w.UpIn != lowRank || w.UpOut != hcDim)
            throw new InvalidDataException($"{prefix}{down}/{up}: expected [{hcDim} -> {lowRank}] and [{lowRank} -> {hcDim}], got [{w.DownIn} -> {w.DownOut}] and [{w.UpIn} -> {w.UpOut}].");
        if (inject is not null)
        {
            var id = tensors[prefix + inject];
            w.Inject = UploadRawTensor(dataBase, id, allocs); w.InjectQt = id.QuantizationType; w.InjectIn = id.Shape[0]; w.InjectOut = id.Shape[1];
            if (w.InjectIn != hcDim || w.InjectOut != streams)
                throw new InvalidDataException($"{prefix}{inject}: expected [{hcDim} -> {streams}], got [{w.InjectIn} -> {w.InjectOut}].");
        }
        return w;
    }

    // ───────────────────────────── IModel MTP surface ─────────────────────────────

    /// <inheritdoc/>
    public bool SupportsMtp => _mtp is not null;

    /// <inheritdoc/>
    /// <remarks>A weight-bandwidth-bound 3B-active MoE: MTP is tried first and the adaptive gate still re-measures.</remarks>
    public long MtpGatePriorBytes => long.MaxValue;

    /// <inheritdoc/>
    public int MtpPreferredDraftTokens => 3;

    /// <inheritdoc/>
    public int MtpMaxDraftTokens => CudaQwen4ExpMtpState.CaptureRows - 1;

    /// <inheritdoc/>
    public IMtpState? CreateMtpState() => CreateMtpState(Config.MaxSequenceLength);

    /// <inheritdoc/>
    public IMtpState? CreateMtpState(int maxSequenceLength)
    {
        if (_mtp is null || _q4 is null) return null;
        _context.MakeCurrent();
        int rowElems = _q4.Streams * Config.HiddenSize;
        return new CudaQwen4ExpMtpState(this, rowElems, (long)rowElems * _q4.ResidualBytesPerElement, Config.NumKvHeads * Config.HeadDim, Math.Max(1, maxSequenceLength), _q4eTq);   // #2299: the head's cells follow the trunk's K/V format, fixed per state
    }

    /// <summary>The state must be in the model's current K/V format: a TurboQuant head never reads F16 cells and the other way round.</summary>
    private void RequireMtpStateFormat(CudaQwen4ExpMtpState st)
    {
        if (!ReferenceEquals(st.Tq, _q4eTq))
            throw new InvalidOperationException("Qwen4Exp CUDA MTP: the head state was created in another K/V format than the model now uses; create a new MTP state.");
    }

    internal (byte[] Codes, byte[] Norms) MtpDownloadBytes(nint codes, long codeBytes, nint norms, long normBytes)
    {
        _context.MakeCurrent();
        _stream.Synchronize();
        var c = new byte[codeBytes]; var n = new byte[normBytes];
        fixed (byte* cp = c) CudaDriverApi.cuMemcpyDtoH_v2((nint)cp, codes, (nuint)codeBytes).ThrowOnError();
        fixed (byte* np = n) CudaDriverApi.cuMemcpyDtoH_v2((nint)np, norms, (nuint)normBytes).ThrowOnError();
        return (c, n);
    }

    private CudaQwen4ExpMtpState? RequireMtpState(IMtpState? state)
    {
        if (state is null || _mtp is null) return null;   // capability off: a state handed to a head-less model is a silent no-op, as for every other model
        return state as CudaQwen4ExpMtpState
            ?? throw new ArgumentException($"qwen4exp on CUDA needs a CudaQwen4ExpMtpState; got {state.GetType().Name}.", nameof(state));
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => ForwardWithMtp(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly: false);

    private ITensor ForwardWithMtp(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState,
        bool lastTokenLogitsOnly)
    {
        var st = RequireMtpState(mtpState);
        if (st is null) return ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, lastTokenLogitsOnly);
        // The engine never speculates under an adapter (the draft head is not adapted, and a verify under an adapter is not the plain greedy of the adapted model);
        // a caller that tries gets a named refusal, as on the Vulkan host, instead of a head that silently pairs adapted residuals with an un-adapted head.
        if (adapter is not null && !DotLLM.Core.Lora.LoraScale.IsZero(adapter))
            throw new NotSupportedException("Qwen4Exp CUDA: MTP speculation does not run under a LoRA adapter (the engine blocks it); pass no MTP state with an adapter.");
        _fwdMtp = st;
        try { return ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, null, lastTokenLogitsOnly); }
        finally { _fwdMtp = null; }
    }

    /// <inheritdoc/>
    public bool SupportsMtpArgMax => _mtp is not null && EnsureMtpArgMax() is not null;

    /// <inheritdoc/>
    public bool SupportsMtpDraftConfidence => SupportsMtpArgMax;

    /// <inheritdoc/>
    public int ForwardMtpArgMax(IMtpState state, int tokenId, int position, out float topProb)
    {
        var st = RequireMtpState(state) ?? throw new ArgumentNullException(nameof(state));
        if (!SupportsMtpArgMax) throw new NotSupportedException("MTP draft confidence needs the device argmax kernel (SupportsMtpDraftConfidence=false).");
        return RunMtpDraft(st, tokenId, position, null, wantConf: true, out topProb);
    }

    private CudaArgMaxF32? EnsureMtpArgMax()
    {
        if (!_mtpArgMaxProbed)
        {
            _context.MakeCurrent();
            _mtpArgMax = CudaArgMaxF32.TryLoad(_kernels.PtxDirectory);
            _mtpArgMaxProbed = true;
        }
        return _mtpArgMax;
    }

    /// <inheritdoc/>
    public ITensor ForwardMtp(IMtpState state, int tokenId, int position)
    {
        var st = RequireMtpState(state) ?? throw new ArgumentNullException(nameof(state));
        var result = UnmanagedTensor.Allocate(new TensorShape(1, Config.VocabSize), DType.Float32, deviceId: -1);
        try { RunMtpDraft(st, tokenId, position, (float*)result.DataPointer); return result; }
        catch { result.Dispose(); throw; }
    }

    /// <inheritdoc/>
    public int ForwardMtpArgMax(IMtpState state, int tokenId, int position)
    {
        var st = RequireMtpState(state) ?? throw new ArgumentNullException(nameof(state));
        return RunMtpDraft(st, tokenId, position, null);
    }

    // ───────────────────────────── scratch / state plumbing (CudaQwen4ExpMtpState) ─────────────────────────────

    internal nint MtpAlloc(long bytes, string what)
    {
        AdmitDeviceGrowth(bytes, what);
        return AllocDevice(bytes);
    }

    internal void MtpCopy(nint dst, nint src, long bytes)
    {
        if (bytes > 0) CudaDriverApi.cuMemcpyDtoDAsync_v2(dst, src, (nuint)bytes, _stream.Handle).ThrowOnError();
    }

    internal void MtpSync() => _stream.Synchronize();

    /// <summary>Makes the context current; false when the model is disposed (its context, and every buffer in it, is gone).</summary>
    internal bool MtpMakeCurrent()
    {
        if (_disposed) return false;
        _context.MakeCurrent();
        return true;
    }

    /// <summary>Copies captured row <paramref name="slot"/> (index into the state's captured buffer) to its pending and carry rows.</summary>
    internal void MtpSeed(CudaQwen4ExpMtpState st, int slot)
    {
        _context.MakeCurrent();
        slot = Math.Clamp(slot + MtpSeedRowShift, 0, st.CapturedTotal - st.CapturedFirst - 1);
        nint src = st.Captured + (nint)((long)slot * st.RowBytes);
        MtpCopy(st.Pending, src, st.RowBytes);
        MtpCopy(st.Carry, src, st.RowBytes);
    }

    /// <summary>Reads one residual row (BF16 or F32 per the arm) back to the host, widened to F32.</summary>
    internal float[] MtpDownloadRow(nint device)
    {
        _context.MakeCurrent();
        _stream.Synchronize();
        var q4 = _q4!;
        int elems = q4.Streams * Config.HiddenSize;
        var result = new float[elems];
        if (q4.Reference)
        {
            fixed (float* p = result) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, device, (nuint)((long)elems * sizeof(float))).ThrowOnError();
        }
        else
        {
            var raw = new ushort[elems];
            fixed (ushort* p = raw) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, device, (nuint)((long)elems * sizeof(ushort))).ThrowOnError();
            for (int i = 0; i < elems; i++) result[i] = BitConverter.Int32BitsToSingle(raw[i] << 16);
        }
        return result;
    }

    internal float[] MtpDownloadCell(nint cells, int cell, int kvElems)
    {
        _context.MakeCurrent();
        _stream.Synchronize();
        var raw = new Half[kvElems];
        fixed (Half* p = raw) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, cells + (nint)((long)cell * kvElems * sizeof(ushort)), (nuint)((long)kvElems * sizeof(ushort))).ThrowOnError();
        return raw.Select(h => (float)h).ToArray();
    }

    private void EnsureMtpScratch(int rows)
    {
        var q4 = _q4!; var head = _mtp!;
        int S = q4.Streams, H = Config.HiddenSize;
        Q4EnsureChunkScratch(rows);
        _state.EnsureCapacity(rows);
        long resBytes = (long)rows * S * H * q4.ResidualBytesPerElement;
        Q4Ensure(ref head.Res, ref head.ResBytes, resBytes, "Qwen4Exp MTP head residual rows");
        Q4Ensure(ref head.Pair, ref head.PairBytes, resBytes, "Qwen4Exp MTP head pairing rows");
        EnsureQ4Arena(rows, ple: false, mtp: true);   // the eh_proj input; no-op after the preparation
    }

    // ───────────────────────────── head graph ─────────────────────────────

    /// <summary>
    /// Front of <paramref name="n"/> head cells: <c>R' = eh_proj([enorm(embed(token)) ; hnorm(R_in[s])])</c> per stream. <paramref name="pairRes"/> and
    /// <paramref name="outRes"/> are <c>[n, hc * hidden]</c> device rows in residual storage and must be distinct. The caller has sized the scratch.
    /// </summary>
    private void MtpFront(ReadOnlySpan<int> tokens, nint pairRes, nint outRes, int n)
    {
        var q4 = _q4!; var head = _mtp!;
        nint streamH = _stream.Handle;
        int H = Config.HiddenSize, S = q4.Streams;
        float eps = Config.NormEpsilon;
        bool reference = q4.Reference, h = !reference;
        Q4EnterStage();
        fixed (int* tp = tokens) CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.TokenIdsDevice, (nint)tp, (nuint)(n * sizeof(int)), streamH).ThrowOnError();
        Q4EmbedRows(tokens, n);   // HiddenState [n, H] F32
        _kernels.LaunchRmsNormF32(_state.HiddenState, head.Enorm, _state.HiddenState, H, eps, n, streamH);
        if (MtpHnormPerStream) _kernels.LaunchQ4eGroupRmsNorm(reference, pairRes, head.Hnorm, q4.Xn, n * S, S, H, eps, streamH);
        else _kernels.LaunchQ4eGroupRmsNorm(reference, pairRes, head.Hnorm, q4.Xn, n, 1, S * H, eps, streamH);
        _kernels.LaunchQ4eMtpCat(reference, _state.HiddenState, q4.Xn, head.Cat, (long)n * S, S, H, streamH);
        // eh_proj = cat(fc_embedding, fc_hidden) along the input dim: one projection over n * S rows of [e ; hn_s] gives fc_embedding(e) + fc_hidden(hn_s).
        Q4Gemm(head.EhProj, head.EhQt, head.Cat, h, q4.Mix, h, H, 2 * H, n * S);
        _kernels.LaunchQ4eMtpToResidual(reference, q4.Mix, outRes, (long)n * S * H, streamH);
    }

    /// <summary>The head's attention projections for <paramref name="rows"/> rows of block input in NormOutput; writes K/V cells starting at <paramref name="cell0"/> (positions already uploaded as cell indices).</summary>
    private void MtpProjectKv(in DeviceFullAttn attn, CudaQwen4ExpMtpState st, int rows, int cell0)
    {
        nint streamH = _stream.Handle;
        int nKv = Config.NumKvHeads, d = Config.HeadDim, kvElems = nKv * d;
        float eps = Config.NormEpsilon;
        nint normOut = _state.NormOutput, k = _state.KScratch, v = _state.VScratch;
        Gemm(attn.KDevice, attn.KQt, normOut, k, attn.KOutputDim, attn.KInputDim, rows);
        Gemm(attn.VDevice, attn.VQt, normOut, v, attn.VOutputDim, attn.VInputDim, rows);
        _kernels.LaunchRmsNormF32(k, attn.KNormDevice, k, d, eps, rows * nKv, streamH);
        _kernels.LaunchRoPEF32(k, k, _state.PositionsDevice, rows, nKv, 0, d, _ropeDim, _ropeTheta, 1, streamH);   // K only: heads = nKv, kv heads = 0
        st.EnsureCells(cell0 + rows);
        if (st.Tq is { } tq)
        {
            // #2299: the head's cells are codes + norms with the trunk's codec (same bits, seeds, centroids), encoded in place at the cell index. A rewritten cell
            // (rollback, then the next draft step) is simply re-encoded: codes and norm of a head vector are self-contained, nothing is checkpointed.
            nint ksigns = Q4Mutation == Q4Mutant.TqMtpHeadKSignsAreV ? tq.SignsV : tq.SignsK;
            long nrb = tq.NormRowBytes, span = rows * nrb;
            bool keepOld = Q4Mutation == Q4Mutant.TqMtpKeepOldNorm;
            if (keepOld)
            {
                Q4Ensure(ref _tqMutScratch, ref _tqMutScratchBytes, 2 * span, "Qwen4Exp TurboQuant mutant scratch");
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_tqMutScratch, st.KNorm + (nint)(cell0 * nrb), (nuint)span, streamH).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_tqMutScratch + (nint)span, st.VNorm + (nint)(cell0 * nrb), (nuint)span, streamH).ThrowOnError();
            }
            _kernels.LaunchTurboQuantEncodeF32(k, tq.Centroids, ksigns, st.K, st.KNorm, rows, d, nKv, tq.Bits, tq.CodeUintsPerVec, tq.Levels, cell0, tq.InvSqrtD, streamH, TqNormFormat.F16);
            _kernels.LaunchTurboQuantEncodeF32(v, tq.Centroids, tq.SignsV, st.V, st.VNorm, rows, d, nKv, tq.Bits, tq.CodeUintsPerVec, tq.Levels, cell0, tq.InvSqrtD, streamH, TqNormFormat.F16);
            if (keepOld)
            {
                CudaDriverApi.cuMemcpyDtoDAsync_v2(st.KNorm + (nint)(cell0 * nrb), _tqMutScratch, (nuint)span, streamH).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoDAsync_v2(st.VNorm + (nint)(cell0 * nrb), _tqMutScratch + (nint)span, (nuint)span, streamH).ThrowOnError();
            }
            return;
        }
        long rowBytes = (long)kvElems * sizeof(ushort);
        _kernels.LaunchConvertF32ToF16(k, st.K + (nint)(cell0 * rowBytes), rows * kvElems, streamH);
        _kernels.LaunchConvertF32ToF16(v, st.V + (nint)(cell0 * rowBytes), rows * kvElems, streamH);
    }

    /// <summary>
    /// Absorbs one trunk chunk into the head, right after the chunk's layers (<c>q4.Residual</c> still holds its residual rows): keeps the rows the next seed may pick
    /// from, writes the K/V cells of every pair <c>(R_{p-1}, token_p)</c> of the chunk and hands the chunk's last row on as the next chunk's carry.
    /// </summary>
    private void AbsorbMtpChunk(CudaQwen4ExpMtpState st, ReadOnlySpan<int> tokens, int firstPosition, int c0, int tc, int capFirst)
    {
        var q4 = _q4!; var head = _mtp!;
        RequireMtpStateFormat(st);
        int S = q4.Streams, H = Config.HiddenSize;
        long rowBytes = (long)S * H * q4.ResidualBytesPerElement;
        nint streamH = _stream.Handle;

        int j0 = Math.Max(0, capFirst - c0);   // rows of this chunk at or past the capture window
        if (j0 < tc) MtpCopy(st.Captured + (nint)((long)(c0 + j0 - capFirst) * rowBytes), q4.Residual + (nint)(j0 * rowBytes), (long)(tc - j0) * rowBytes);

        int js = firstPosition + c0 == 0 ? 1 : 0;   // the token at position 0 has no preceding residual and owns no cell
        int m = tc - js;
        if (m > 0)
        {
            EnsureMtpScratch(m);
            // Pair rows: the cell of chunk row j pairs with R_{j-1}: the carried row for j == 0, else the chunk's row j - 1 (the mutant pairs row j with itself).
            if (MtpPairSameRow) MtpCopy(head.Pair, q4.Residual + (nint)(js * rowBytes), (long)m * rowBytes);
            else if (js == 0)
            {
                MtpCopy(head.Pair, st.Carry, rowBytes);
                if (m > 1) MtpCopy(head.Pair + (nint)rowBytes, q4.Residual, (long)(m - 1) * rowBytes);
            }
            else MtpCopy(head.Pair, q4.Residual, (long)m * rowBytes);

            int cell0 = firstPosition + c0 + js - 1;   // the cell of the token at position p sits at p - 1
            UploadCellPositions(cell0, m);
            MtpFront(tokens.Slice(js, m), head.Pair, head.Res, m);
            Q4GrReadFrom(head.AttnGr, head.Res, m, wantInject: false);
            Q4EnterStage();
            MtpProjectKv(head.Layer.FullAttn!.Value, st, m, cell0);
            MtpAbsorbedCells += m;
        }
        MtpAbsorbedChunks++;
        if (!MtpSkipChunkCarry) MtpCopy(st.Carry, q4.Residual + (nint)((long)(tc - 1) * rowBytes), rowBytes);
    }

    private void UploadCellPositions(int cell0, int rows)
    {
        int[] pos = System.Buffers.ArrayPool<int>.Shared.Rent(rows);
        try
        {
            for (int i = 0; i < rows; i++) pos[i] = cell0 + i;
            fixed (int* pp = pos) CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.PositionsDevice, (nint)pp, (nuint)(rows * sizeof(int)), _stream.Handle).ThrowOnError();
            _stream.Synchronize();   // the rented host buffer goes back to the pool right away
        }
        finally { System.Buffers.ArrayPool<int>.Shared.Return(pos); }
    }

    /// <summary>One head draft step at <paramref name="position"/>: returns the argmax token and, when <paramref name="logitsHost"/> is given, fills it with the full logit row.</summary>
    private int RunMtpDraft(CudaQwen4ExpMtpState st, int tokenId, int position, float* logitsHost) => RunMtpDraft(st, tokenId, position, logitsHost, wantConf: false, out _);

    /// <summary>As above; with <paramref name="wantConf"/> the device argmax also yields the top-1 softmax probability (#2239 M2).</summary>
    private int RunMtpDraft(CudaQwen4ExpMtpState st, int tokenId, int position, float* logitsHost, bool wantConf, out float topProb)
    {
        topProb = float.NaN;
        var head = _mtp ?? throw new NotSupportedException("No MTP head is attached (SupportsMtp=false).");
        RequireMtpStateFormat(st);
        var q4 = _q4!;
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (position < 1)
            throw new ArgumentOutOfRangeException(nameof(position), "An MTP cell pairs a token with the residual of the position before it: position must be >= 1.");
        if ((uint)tokenId >= (uint)Config.VocabSize) throw new ArgumentOutOfRangeException(nameof(tokenId));
        int cell = position - 1;
        if (cell > Math.Max(st.CurrentLength - 1, 0))
            throw new InvalidOperationException($"MTP draft step at position {position} but the head holds {Math.Max(st.CurrentLength - 1, 0)} cells (needs {cell}).");

        _context.MakeCurrent();
        var lw = head.Layer;
        nint streamH = _stream.Handle;
        int H = Config.HiddenSize, S = q4.Streams;
        int nH = Config.NumAttentionHeads, nKv = Config.NumKvHeads, d = Config.HeadDim;
        float eps = Config.NormEpsilon;
        long rowBytes = (long)S * H * q4.ResidualBytesPerElement;
        st.EnsureCells(cell + 1);   // #2292: before the scratch is in use, so a cell growth on a full card can take the prefill scratch's memory
        // Prepared like a one-row trunk forward: what a draft allocates is admitted, belongs to the planner (so it yields between steps) and is complete before the step changes anything.
        var argMaxKernel = logitsHost is null ? EnsureMtpArgMax() : null;   // loading it allocates its 4-byte result
        _q4FixedStream = false;
        Q4Scratch.Prepare(1, 1, 0);
        using var inUse = Q4Scratch.Use();
        using var late = CountLateAllocations();
        if (st.CurrentLength > position) st.Rollback(position);   // a smaller position discards the speculative steps beyond it
        EnsureMtpScratch(1);
        UploadCellPositions(cell, 1);
        Span<int> tok = [tokenId];
        MtpFront(tok, st.Pending, head.Res, 1);

        // ── token mixer: GR read -> dense attention over the head's own cells -> GR write ──
        Q4GrReadFrom(head.AttnGr, head.Res, 1, wantInject: true);
        var attn = lw.FullAttn!.Value;
        nint normOut = _state.NormOutput, qgBuf = _state.QGateScratch, q = _state.QScratch, gate = _state.GateScratch, attnOut = _state.AttnOutput;
        Q4EnterStage();
        Gemm(attn.QDevice, attn.QQt, normOut, qgBuf, attn.QOutputDim, attn.QInputDim, 1);
        _kernels.LaunchQ4eSplitQGate(qgBuf, q, gate, 1, nH, d, streamH);
        _kernels.LaunchRmsNormF32(q, attn.QNormDevice, q, d, eps, nH, streamH);
        // K / V first (norm + rope + cell write), then rope the query at the same cell position.
        MtpProjectKv(attn, st, 1, cell);
        _kernels.LaunchRoPEF32(q, q, _state.PositionsDevice, 1, nH, 0, d, _ropeDim, _ropeTheta, 1, streamH);
        if (st.Tq is { } tq) _kernels.LaunchTqRotateQF32(q, 1, nH, d, tq.SignsK, streamH);   // #2299: into K code space after RoPE
        int maxWindow = CudaKernels.Qwen4ExpMaxDenseWindow(d);
        int window = Math.Min(maxWindow, cell + 1);
        if (cell + 1 > maxWindow && Interlocked.Exchange(ref _mtpWindowTruncationLogged, 1) == 0)
            Console.Error.WriteLine($"[dotllm] WARNING: Qwen4Exp CUDA MTP head attention covers only the trailing {maxWindow} of {cell + 1} cells " +
                "(shared-memory window limit); drafts past this context are approximate (draft-only: the verify forward decides every emitted token), so acceptance may drop.");
        if (st.Tq is { } tqh)
        {
            _kernels.LaunchQ4eDenseWindowAttentionTq(q, st.K, st.V, st.KNorm, st.VNorm, tqh.Centroids, _state.PositionsDevice, attnOut, 0, 1, nH, nKv, d, window, 1.0f / MathF.Sqrt(d), tqh.Bits, tqh.CodeUintsPerVec, Q4TqKernelMutant, streamH);
            _kernels.LaunchTqRotateO(attnOut, 1, nH, d, tqh.SignsV, streamH);   // back to original space BEFORE the gate
        }
        else _kernels.LaunchQ4eDenseWindowAttention(q, st.K, st.V, _state.PositionsDevice, attnOut, 0, 1, nH, nKv, d, window, 1.0f / MathF.Sqrt(d), streamH);
        if (_kernels.HasElementwiseF32) _kernels.LaunchSigmoidMulF32(attnOut, gate, (long)nH * d, streamH);
        else LaunchSigmoidMulHostFallback(attnOut, gate, (long)nH * d);
        Gemm(attn.ODevice, attn.OQt, attnOut, _state.NormOutput, attn.OOutputDim, attn.OInputDim, 1);
        _kernels.LaunchQ4eWrite(q4.Reference, head.Res, _state.NormOutput, q4.Gains, 1, S, H, streamH);

        // ── MoE (the head's own 512-expert layer; routed experts on the device or the CPU leg) ──
        Q4GrReadFrom(head.FfnGr, head.Res, 1, wantInject: true);
        ForwardMoeBody(head.Layer, Config.NumLayers, 1, H);
        _kernels.LaunchQ4eWrite(q4.Reference, head.Res, _state.NormOutput, q4.Gains, 1, S, H, streamH);

        MtpCopy(st.Pending, head.Res, rowBytes);   // the next draft step's input residual (before the head mixer)

        // ── head mixer + the trunk's LM head ──
        Q4GrReadFrom(head.HeadGr, head.Res, 1, wantInject: false);   // the head's OWN mixer (nextn.hc_head_*), not the trunk's output_hc_*
        _state.EnsureLogitsCapacity(1);
        GemmLmHead(_outputDevice, _outputQt, _state.NormOutput, _state.Logits, _outputOutputDim, _outputInputDim, 1);
        st.MarkCovered(position);
        MtpDraftSteps++;

        int vocab = Config.VocabSize;
        if (argMaxKernel is { } argMax)
        {
            argMax.Launch(_state.Logits, vocab, streamH, wantConf);
            _stream.Synchronize();
            if (wantConf) topProb = argMax.Confidence;
            return argMax.Result;
        }
        _stream.Synchronize();
        var host = logitsHost is not null ? new Span<float>(logitsHost, vocab) : new float[vocab];
        fixed (float* hp = host) CudaDriverApi.cuMemcpyDtoH_v2((nint)hp, _state.Logits, (nuint)((long)vocab * sizeof(float))).ThrowOnError();
        return TensorPrimitives.IndexOfMax((ReadOnlySpan<float>)host);
    }

    /// <summary>Disposes the head and the draft-argmax kernel (called from <see cref="Dispose"/>).</summary>
    private void DisposeMtp()
    {
        _mtp?.Dispose();
        _mtp = null;
        _mtpArgMax?.Dispose();
        _mtpArgMax = null;
    }
}
