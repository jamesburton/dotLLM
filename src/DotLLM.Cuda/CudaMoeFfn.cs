using DotLLM.Core.Configuration;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// GPU forward pass for one Mixture-of-Experts SwiGLU FFN layer — Phase 1
/// F32 path. Runs the equivalent of
/// <c>DotLLM.Cpu.Kernels.MoeSwiGluMlp.ExecuteWithSharedExpert</c>:
/// per-token routing softmax + top-k pick → optional renorm → per-expert
/// SwiGLU MLP (gate/up/swiglu/down) accumulated into the output → unconditional
/// shared-expert SwiGLU MLP(s) (optionally sigmoid-gated) summed into the
/// output.
/// </summary>
/// <remarks>
/// <para>
/// <b>F32 throughout.</b> Inputs / outputs / weights are F32. Phase 1 keeps
/// the entire MoE pipeline in F32 to match the CPU oracle byte-for-byte
/// algorithmically (numerical drift comes only from the order of GPU
/// floating-point reductions). Quantized / FP16 paths are an explicit
/// follow-up.
/// </para>
/// <para>
/// <b>Routing dispatch.</b> The router GEMV runs on GPU and the resulting
/// top-k indices are downloaded to host (small: <c>seqLen × topK × 4 bytes</c>
/// — for decode that's typically &lt; 32 bytes). Host then iterates active
/// experts and issues the per-expert gather/GEMM/SwiGLU/GEMM/axpy launches.
/// This is the same bucketing strategy as the CPU oracle and is ~bit-identical
/// modulo cuBLAS reduction order.
/// </para>
/// <para>
/// <b>Caller scratch contract.</b> The forward needs scratch buffers for the
/// router logits, top-k indices/weights, per-expert bucket scratch, gathered
/// inputs, gate/up/silu/down per-expert batches, plus shared-expert scratch.
/// The caller passes these via <see cref="CudaMoeScratch"/> — sized once for
/// the maximum (<c>seqLen</c>, <c>numExperts</c>, <c>topK</c>) the model
/// handles, reused across layers and across calls.
/// </para>
/// <para>
/// <b>Output overwrite.</b> The output is fully overwritten — the kernel
/// zero-clears it before accumulating expert contributions. This matches
/// the CPU oracle's contract (the per-token <c>acc.Clear()</c> + final copy
/// to output).
/// </para>
/// </remarks>
public static unsafe class CudaMoeFfn
{
    /// <summary>
    /// Runtime gate for the batched I2_S GEMM kernel (issue #250) in <see cref="ForwardBitNetI2S"/>'s
    /// per-expert gate/up/down projections. Mirrors <c>MatMul.I2S.I2SGemmTile</c>'s
    /// <c>DOTLLM_I2S_TILE</c> convention on the CPU side: defaults to on (when the kernel is loaded —
    /// see <see cref="CudaKernels.HasI2SBatchedGemm"/>), overridable via
    /// <c>DOTLLM_I2S_MOE_BATCHED_GEMM=0</c> to force the original per-row-GEMV-call loop for A/B
    /// comparison (this is exactly how <c>CudaMoeFfnBitNetI2SBatchedGemmTests</c> exercises both
    /// paths against the CPU oracle and each other within one test process).
    /// </summary>
    private static readonly bool UseI2SBatchedGemm = ResolveUseI2SBatchedGemm();

    private static bool ResolveUseI2SBatchedGemm()
    {
        string? env = Environment.GetEnvironmentVariable("DOTLLM_I2S_MOE_BATCHED_GEMM");
        return env is not ("0" or "false" or "off");
    }

    /// <summary>
    /// Router logits <c>[seqLen, numExperts] = hidden @ router^T</c>. An F32 router goes through cuBLAS (unchanged); a Q8_0 router (#2239, opt-in per host) is read in place by
    /// <see cref="CudaKernels.LaunchMoeRouterQ8"/>, F32 activations and accumulation.
    /// </summary>
    internal static void RouterLogits(nint cublasHandle, CudaKernels kernels, nint hiddenF32, CudaMoeLayerWeights weights, nint logitsF32, int seqLen, nint stream)
    {
        if (weights.RouterQuantType == QuantizationType.BF16)
            kernels.LaunchMoeRouterBf16(weights.Router, hiddenF32, logitsF32, weights.NumExperts, weights.HiddenSize, seqLen, stream);
        else if (weights.RouterQuantType == QuantizationType.Q8_0)
            kernels.LaunchMoeRouterQ8(weights.Router, hiddenF32, logitsF32, weights.NumExperts, weights.HiddenSize, seqLen, stream);
        else
            CudaGemm.LinearF32(cublasHandle, hiddenF32, weights.Router, logitsF32, seqLen, weights.HiddenSize, weights.NumExperts, stream);
    }

    /// <summary>
    /// Runs one MoE SwiGLU FFN layer's forward pass on the GPU.
    /// </summary>
    /// <param name="hiddenF32">Device pointer to F32 input <c>[seqLen, hiddenSize]</c>.</param>
    /// <param name="outputF32">Device pointer to F32 output <c>[seqLen, hiddenSize]</c>. Fully overwritten.</param>
    /// <param name="seqLen">Number of tokens this call processes (decode = 1).</param>
    /// <param name="weights">Per-layer MoE weights bundle.</param>
    /// <param name="scratch">Caller-owned scratch (see <see cref="CudaMoeScratch"/>).</param>
    /// <param name="cublasHandle">cuBLAS handle for F32 GEMM/GEMV.</param>
    /// <param name="kernels">Loaded PTX kernel module.</param>
    /// <param name="stream">CUDA stream.</param>
    /// <param name="forceUseI2SBatchedGemm">
    /// Test-only override for the <see cref="MoePrecision.BitNetI2S"/> path's batched-GEMM-vs-
    /// per-row-loop choice (issue #250). <c>null</c> (the production default) defers to
    /// <see cref="UseI2SBatchedGemm"/> (env-var-gated, resolved once per process). Non-null forces
    /// one path within a single process regardless of the env var — <c>UseI2SBatchedGemm</c> is a
    /// <c>static readonly</c> resolved once at type-load, so it cannot be toggled per-call at
    /// runtime; this parameter exists so a single test can three-way-compare the CPU oracle against
    /// BOTH GPU paths without spawning separate processes. Ignored for non-BitNetI2S precisions.
    /// </param>
    /// <param name="lora">Optional per-expert LoRA hook (#2108); non-null forces the per-expert loop and adds each expert's delta. Null = unchanged.</param>
    public static void Forward(
        nint hiddenF32, nint outputF32, int seqLen, CudaMoeLayerWeights weights,
        CudaMoeScratch scratch, nint cublasHandle, CudaKernels kernels, nint stream,
        bool? forceUseI2SBatchedGemm = null, CudaMoeLoraHook? lora = null)
        => ForwardCore(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, forceUseI2SBatchedGemm, false, null, null, lora: lora);

    /// <summary>
    /// <see cref="Forward(nint, nint, int, CudaMoeLayerWeights, CudaMoeScratch, nint, CudaKernels, nint, bool?, CudaMoeLoraHook?)"/> for a model whose MoE layers may keep their routed experts on the CPU (<c>--cpu-moe</c>,
    /// #1187): a layer with <see cref="CudaMoeLayerWeights.HostExperts"/> runs them through <paramref name="hostExperts"/>.
    /// </summary>
    internal static void ForwardWithHostExperts(
        nint hiddenF32, nint outputF32, int seqLen, CudaMoeLayerWeights weights,
        CudaMoeScratch scratch, nint cublasHandle, CudaKernels kernels, nint stream, CudaMoeHostExperts? hostExperts,
        DotLLM.Models.Architectures.MoeLayerWeights? nextHostLayer = null, bool graphSafe = false, CudaMoeLoraHook? lora = null)
        => ForwardCore(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, null, false, null, hostExperts,
            nextHostLayer, graphSafe, lora);

    /// <summary>Runs the expert body after architecture-specific routing populated scratch TopkIdx/TopkWeight.</summary>
    internal static void ForwardWithPrecomputedRouting(
        nint hiddenF32, nint outputF32, int seqLen, CudaMoeLayerWeights weights,
        CudaMoeScratch scratch, nint cublasHandle, CudaKernels kernels, nint stream,
        Action<nint, nint, nint, int, int, int, nint>? packedQ4Projection = null, CudaMoeLoraHook? lora = null)
        => ForwardCore(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, null, true, packedQ4Projection, null, lora: lora);

    /// <summary>Test seam (null in production): called once per MoE layer invocation with the selected expert ids, token-major <c>[seqLen * topK]</c>, after the router's top-k. Reading them synchronises the stream and downloads them, so a tap must not be set while a decode graph captures (an adapter forward never captures).</summary>
    internal static Action<int[]>? RoutingTap { get; set; }

    /// <summary>
    /// Test seam (null in production): called after each per-expert packed-Q4_0 down rescale with the row factors <c>2^k</c> of that expert's rows (1 = untouched). Reading them
    /// synchronises the stream and downloads them, so a tap must not be set while a decode graph captures (an adapter forward never captures). A test uses it to prove its
    /// fixture drives rows past the 1024 guard (k >= 2), the precondition of the down-delta order test.
    /// </summary>
    internal static Action<float[]>? DownRowScaleTap { get; set; }

    /// <summary>Test seam (mutant, false in production): the per-expert down LoRA delta joins AFTER the multiply back instead of before it, the pre-#2210 order, which leaves the delta too small by the row factor.</summary>
    internal static bool DownDeltaAfterRescaleMutant { get; set; }

    private static void TapDownRowScale(Action<float[]> tap, nint downRowScale, int rows, nint stream)
    {
        var f = new float[rows];
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
        fixed (float* p = f)
            CudaDriverApi.cuMemcpyDtoH_v2((nint)p, downRowScale, (nuint)((long)rows * sizeof(float))).ThrowOnError();
        tap(f);
    }

    private static void ForwardCore(
        nint hiddenF32, nint outputF32, int seqLen, CudaMoeLayerWeights weights,
        CudaMoeScratch scratch, nint cublasHandle, CudaKernels kernels, nint stream,
        bool? forceUseI2SBatchedGemm, bool routingAlreadyComputed,
        Action<nint, nint, nint, int, int, int, nint>? packedQ4Projection, CudaMoeHostExperts? hostExperts,
        DotLLM.Models.Architectures.MoeLayerWeights? nextHostLayer = null, bool graphSafe = false, CudaMoeLoraHook? lora = null)
    {
        if (lora is not null && graphSafe)
            throw new DotLLM.Core.Lora.LoraNotSupportedException(typeof(CudaMoeFfn),
                "MoE LoRA has no hook in a graph-captured decode.");
        // CPU-resident experts (--cpu-moe, #1187) take the adapter through the CPU leg (#2143): the router / shared-expert deltas are applied here on the GPU, the routed-expert deltas by the CPU kernel
        // (the adapter is passed to Run per call: nothing adapter-related is kept on the shared host-expert object, so a replayed decode graph can never pick up an earlier adapter's deltas).
        if (!kernels.HasMoeKernels)
            throw new InvalidOperationException(
                "MoE kernels not available. Compile native/kernels/moe_ffn.cu to PTX.");

        if (seqLen <= 0) return;

        // BitNet-ternary (I2_S) routed experts (issue #246): entirely different per-expert
        // body (relu²·GLU + per-expert FFN Sub-LN, ternary GEMV instead of cuBLAS SwiGLU
        // GEMM) — dispatched to a dedicated method rather than threading a third branch
        // through every step below (mirrors CudaGemma4Ffn's precedent of a sibling forward
        // method for a structurally-different MoE variant).
        if (weights.Precision == MoePrecision.BitNetI2S)
        {
            ForwardBitNetI2S(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream,
                forceUseI2SBatchedGemm, lora);
            return;
        }

        int hidden = weights.HiddenSize;
        int E = weights.NumExperts;
        int K = weights.NumExpertsPerTok;
        int I = weights.MoeIntermediateSize;
        int totalAssign = seqLen * K;

        scratch.EnsureCapacity(seqLen, weights);

        // ── Step 1: clear output ──
        kernels.LaunchMoeZeroF32(outputF32, seqLen * hidden, stream);

        if (!routingAlreadyComputed)
        {
            // ── Step 2: routing GEMV — logits[seqLen, numExperts] = hidden @ router^T ──
            RouterLogits(cublasHandle, kernels, hiddenF32, weights, scratch.Logits, seqLen, stream);

            // ── Step 2a: router LoRA (#2131): llama.cpp adapts gate_inp, so the delta joins the raw logits BEFORE the router bias, softmax and top-k ──
            if (lora?.Mutation != CudaMoeLoraHook.Mutant.RouterAfterTopk)
                lora?.ApplySite(kernels, stream, "mlp.gate", hiddenF32, scratch.Logits, seqLen);

            // ── Step 2b: additive router bias (gpt-oss, issue #348) ──
            // MUST run before softmax/top-k — same ordering as ForwardBitNetI2S's identity-MoTE
            // router bias (bias shifts both the top-k argmax AND the softmax probabilities).
            // RouterBiasF32 (gpt-oss, #348) and GateBiasF32 (identity-MoTE/BitNet, #246) are both
            // additive router biases; Forward (unlike ForwardBitNetI2S) may see either depending on
            // which loader populated this layer, so check both.
            nint effectiveRouterBias = weights.RouterBiasF32 != 0 ? weights.RouterBiasF32 : weights.GateBiasF32;
            if (effectiveRouterBias != 0)
            {
                if (!kernels.HasMoeGateBiasAdd)
                    throw new InvalidOperationException(
                        "MoE layer has a router bias but moe_gate_bias_add_f32 is not available. " +
                        "Recompile native/kernels/moe_ffn.cu to PTX.");
                kernels.LaunchMoeGateBiasAddF32(scratch.Logits, effectiveRouterBias, seqLen, E, stream);
            }

            // ── Steps 3-4: per-token sigmoid (Flint, renorm folded in) or softmax + top-k, then optional renorm ──
            if (weights.SigmoidGating)
            {
                kernels.LaunchMoeSigmoidTopk(
                    scratch.Logits, scratch.TopkIdx, scratch.TopkWeight,
                    seqLen, E, K, weights.NormTopKProb, stream);
            }
            else
            {
                kernels.LaunchMoeSoftmaxTopk(
                    scratch.Logits, scratch.TopkIdx, scratch.TopkWeight,
                    seqLen, E, K, stream);
                if (weights.NormTopKProb)
                    kernels.LaunchMoeRenormTopk(scratch.TopkWeight, seqLen, K, stream);
            }

            // Test seams (null / not the mutant in production): the mutant applies the router delta only now, after the selection; the tap reads the selection.
            if (lora?.Mutation == CudaMoeLoraHook.Mutant.RouterAfterTopk)
                lora.ApplySite(kernels, stream, "mlp.gate", hiddenF32, scratch.Logits, seqLen);
            if (RoutingTap is { } tap)
            {
                CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
                var ids = new int[totalAssign];
                fixed (int* p = ids)
                    CudaDriverApi.cuMemcpyDtoH_v2((nint)p, scratch.TopkIdx, (nuint)((long)totalAssign * sizeof(int))).ThrowOnError();
                tap(ids);
            }
        }

        // Device-routed decode (#1182): a resident layer on the fully grouped Q4_1 body builds its pointer arrays from the
        // device top-k ids, so the host neither waits for the routing nor reads it back.
        if (lora is null && seqLen == 1 && weights.HostExperts is null && CanRouteOnDevice(weights, kernels, packedQ4Projection))
        {
            kernels.LaunchMoeBuildGroupedPtrs(scratch.TopkIdx, scratch.ExpertTable(weights), scratch.GroupedPtrArrays,
                E, K, scratch.GroupedGateF16, scratch.GroupedUpF16, (long)I * sizeof(ushort), stream);
            LaunchGroupedGateUp(hiddenF32, weights, scratch, kernels, stream, K, hidden, I);
            LaunchGroupedDownQ4_1(outputF32, scratch, kernels, stream, K, hidden, I);
            RunSharedExperts(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, packedQ4Projection);
            Interlocked.Increment(ref s_deviceRoutedCalls);
            return;
        }

        // Graph-captured decode of a CPU-expert layer (#1210): the same copies, but the CPU leg runs as a host function on the
        // stream instead of after a host sync. The shared expert is queued first, as on the eager path, so the sum is the same.
        if (graphSafe)
        {
            if (seqLen != 1 || weights.HostExperts is not { } graphHost || hostExperts is null)
                throw new InvalidOperationException("Only single-token calls of CPU-expert layers take the graph-safe MoE path.");
            hostExperts.EnqueueDownload(graphHost, hiddenF32, scratch.TopkWeight, seqLen, stream);
            CudaDriverApi.cuMemcpyDtoHAsync_v2(scratch.HostTopkIdx, scratch.TopkIdx,
                (nuint)((long)totalAssign * sizeof(int)), stream).ThrowOnError();
            RunSharedExperts(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, packedQ4Projection);
            hostExperts.EnqueueRun(graphHost, scratch.HostTopkIdx, seqLen, scratch.DownBatch, stream);
            kernels.LaunchMoeAxpyUnweightedF32(outputF32, scratch.DownBatch, seqLen, hidden, stream);
            return;
        }

        // ── Step 5: download top-k indices to host so we can dispatch
        // per-expert grouped batches. Per-token weights stay device-resident —
        // the per-expert axpy reads them from device memory by (token, slot)
        // index. ──
        // One round trip: the ids (and, for a CPU-expert layer, the CPU leg's inputs) are queued as async copies into pinned
        // memory and the stream is synchronised once (#1202; a sync copy each cost a link round trip on an eGPU).
        if (weights.HostExperts is { } hostInputs && hostExperts is not null)
            hostExperts.EnqueueDownload(hostInputs, hiddenF32, scratch.TopkWeight, seqLen, stream);
        CudaDriverApi.cuMemcpyDtoHAsync_v2(scratch.HostTopkIdx, scratch.TopkIdx,
            (nuint)((long)totalAssign * sizeof(int)), stream).ThrowOnError();
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
        var topkIdxHost = new ReadOnlySpan<int>((void*)scratch.HostTopkIdx, totalAssign);

        // CPU-expert layer (#1187): queue the shared expert on the device first so it overlaps the CPU leg, then add the
        // routed sum. shared + routed is one addition per element, so the order matches the resident path's routed + shared.
        if (weights.HostExperts is { } hostMoe)
        {
            if (hostExperts is null)
                throw new InvalidOperationException("This MoE layer keeps its routed experts on the CPU, but no CPU leg was supplied.");
            if (lora is null && TryRunHostLayerSplit(hiddenF32, outputF32, seqLen, weights, hostMoe, nextHostLayer, scratch, cublasHandle,
                    kernels, stream, hostExperts, topkIdxHost, packedQ4Projection))   // the GPU/CPU split streams experts to the device: an adapter runs the whole layer on the CPU leg
                return;
            RunSharedExperts(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, packedQ4Projection, lora);
            hostExperts.Run(hostMoe, topkIdxHost, seqLen, scratch.DownBatch, stream, lora?.Source, lora?.Layer ?? -1);
            kernels.LaunchMoeAxpyUnweightedF32(outputF32, scratch.DownBatch, seqLen, hidden, stream);
            return;
        }

        if (lora is null && CanRunBucketed(seqLen, weights, kernels))   // an adapter takes the per-expert loop below, where each expert's rows are one GEMM
        {
            int[] rowOffsets = PrepareBuckets(hiddenF32, seqLen, weights, scratch, kernels, stream, topkIdxHost);
            int wave = TestBucketWave > 0 ? TestBucketWave : E;
            for (int e = 0; e < E; e += wave)
                RunBucketedExperts(e, Math.Min(e + wave, E), weights.GateProj, weights.UpProj, weights.DownProj, rowOffsets,
                    weights, scratch, cublasHandle, kernels, stream, packedQ4Projection);
            kernels.LaunchMoeCombineBucketedF32(outputF32, scratch.DownBatch, scratch.TopkWeight,
                scratch.TokenIndices + (nint)((long)totalAssign * sizeof(int)), seqLen, hidden, K, stream);
            RunSharedExperts(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, packedQ4Projection);
            return;
        }

        // ── Step 6: bucket assignments per expert (host-side) ──
        // counts[e] = number of (token, slot) assignments routed to expert e.
        Span<int> counts = stackalloc int[E];
        counts.Clear();
        for (int i = 0; i < totalAssign; i++)
        {
            int e = topkIdxHost[i];
            if ((uint)e < (uint)E) counts[e]++;
        }

        // Per-expert offset cursor + per-assignment (tokenIdx, slot) lookup.
        // For each expert e with batch B>0 we need:
        //   bucketTokens[start..start+B) = list of token ids in routing order
        //   bucketSlots[start..start+B)  = matching slot ids
        // The slot is needed only for the final axpy weight lookup —
        // weight[tok * K + slot]. We pack both into a single cursor walk.
        int activeExperts = 0;
        for (int e = 0; e < E; e++) if (counts[e] > 0) activeExperts++;

        Span<int> offsets = stackalloc int[E + 1];
        int running = 0;
        for (int e = 0; e < E; e++)
        {
            offsets[e] = running;
            running += counts[e];
        }
        offsets[E] = running;

        int[] bucketTokens = new int[totalAssign];
        int[] bucketSlots = new int[totalAssign];
        Span<int> cursor = stackalloc int[E];
        for (int e = 0; e < E; e++) cursor[e] = offsets[e];
        for (int t = 0; t < seqLen; t++)
        {
            for (int slot = 0; slot < K; slot++)
            {
                int e = topkIdxHost[t * K + slot];
                if ((uint)e >= (uint)E) continue;
                int pos = cursor[e]++;
                bucketTokens[pos] = t;
                bucketSlots[pos] = slot;
            }
        }

        // ── Step 7: per-expert grouped path ──
        // For each active expert e:
        //   1. Upload bucketTokens slice to device (via scratch.TokenIndices).
        //   2. Gather the token rows from hidden into scratch.GatheredInput
        //      [batch, hidden].
        //   3. GEMM gate[batch, I] = gathered[batch, hidden] × W1_e[I, hidden]^T
        //      GEMM up  [batch, I] = gathered[batch, hidden] × W3_e[I, hidden]^T
        //   4. SwiGLU element-wise on (gate, up) → silu[batch, I].
        //   5. GEMM down[batch, hidden] = silu[batch, I] × W2_e[hidden, I]^T
        //   6. For each row b in [0, batch), the per-(token, slot) axpy:
        //      output[bucketTokens[b], :] += topkWeight[bucketTokens[b], bucketSlots[b]] * down[b, :]
        // We'd ideally fuse axpy across all batch rows by walking each per
        // (token, slot) pair, but slots vary across the bucket. So we group
        // batches by slot — issuing one axpy launch per (expert, slot) pair.

        // ── Phase B fast path: grouped quantized GEMV across K_active experts ──
        // For decode (seqLen=1) every active expert has batch=1 and reads the same
        // single hidden row. We can collapse all K_active gate / up projections into
        // ONE kernel launch each (instead of per-expert) by passing the K_active
        // weight pointers as device-resident arrays.
        //
        // Eligibility: Quantized precision + seqLen=1 + hidden % 256 == 0 + a
        // grouped-GEMV kernel exists for the gate/up dtype (Q4_K only at v1).
        //
        // When eligible we precompute gate/up F32 outputs for all active experts
        // into _gateBatch / _upBatch (each laid out as [K_active, I]). The per-
        // expert loop below then skips the gate/up ProjectF32OrQuant calls and
        // just slices into the already-populated buffers.
        bool useGrouped = lora is null && weights.Precision == MoePrecision.Quantized
            && seqLen == 1
            && (hidden % CudaKernels.MoeGroupedGemvKAlignment(weights.GateProjQuantType)) == 0
            && kernels.HasMoeGroupedGemv(weights.GateProjQuantType)
            && kernels.HasMoeGroupedGemv(weights.UpProjQuantType)
            && weights.GateProjQuantType == weights.UpProjQuantType
            && weights.GateExpsBiasF32 == 0 && weights.UpExpsBiasF32 == 0
            && activeExperts > 0;

        // Map global expert id e → local index in the [0, K_active) compacted array.
        // For inactive experts the map entry stays -1. Stack-allocated since E is
        // bounded by numExperts (≤ 256 for any model we ship today).
        Span<int> expertLocalIdx = stackalloc int[E];
        for (int i = 0; i < E; i++) expertLocalIdx[i] = -1;
        int kActive = 0;
        for (int e = 0; e < E; e++)
        {
            if (counts[e] == 0) continue;
            expertLocalIdx[e] = kActive++;
        }

        // Fully grouped Q4_1 decode body (#1172): one SwiGLU, one grouped down GEMV and one weighted combine over all
        // K_active experts instead of the per-expert upload / SwiGLU / down / axpy loop (~4 launches + a sync copy per
        // expert). Same math; the combine runs in the loop's expert order.
        bool groupedDown = useGrouped && weights.DownProjQuantType == QuantizationType.Q4_1
            && kernels.HasQ4_1Gemm && kernels.HasMoeGroupedDownQ4_1 && (I & 31) == 0
            && weights.DownExpsBiasF32 == 0 && !weights.UseSwiGluOai && packedQ4Projection is null;

        if (useGrouped && kActive > 0)
        {
            DispatchGroupedGateUp(
                hiddenF32, weights, scratch, kernels, stream,
                expertLocalIdx: expertLocalIdx, kActive: kActive,
                hidden: hidden, I: I,
                downSlots: groupedDown ? bucketSlots.AsSpan(0, totalAssign) : default,
                downOffsets: groupedDown ? offsets : default);
        }

        if (groupedDown && kActive > 0)
            LaunchGroupedDownQ4_1(outputF32, scratch, kernels, stream, kActive, hidden, I);

        for (int e = 0; e < E && !groupedDown; e++)
        {
            int batch = counts[e];
            if (batch == 0) continue;
            int start = offsets[e];

            // For the Phase-B grouped path, expert e's gate/up F32 outputs
            // already live at offset [e_local * I, (e_local+1) * I) in
            // _gateBatch / _upBatch. The remaining work (swiglu / down / axpy)
            // is identical to the per-expert path; we just rebase the swiglu
            // input pointers and skip the per-expert gate/up projection calls.
            int eLocal = useGrouped ? expertLocalIdx[e] : 0;
            long gateOff = useGrouped ? (long)eLocal * I * sizeof(float) : 0;
            long upOff = useGrouped ? (long)eLocal * I * sizeof(float) : 0;

            if (!useGrouped)
            {
                // 1. Upload bucketTokens slice (only this expert's section).
                // Sync HtoD: source is pageable managed memory, and the next
                // loop iteration may overwrite or invalidate the bucketTokens
                // pointer through array bounds reuse. cuMemcpyHtoD_v2 returns
                // only after the copy is staged, so it's safe to keep the
                // source pointer scoped to the `fixed` block.
                fixed (int* tp = bucketTokens)
                {
                    CudaDriverApi.cuMemcpyHtoD_v2(
                        scratch.TokenIndices + (nint)((long)start * sizeof(int)),
                        (nint)(tp + start),
                        (nuint)((long)batch * sizeof(int))).ThrowOnError();
                }

                // 2. Gather hidden rows.
                kernels.LaunchMoeGatherTokenRowsF32(
                    hiddenF32, scratch.GatheredInput,
                    scratch.TokenIndices + (nint)((long)start * sizeof(int)),
                    batch, hidden, stream);

                // 3. GEMMs gate / up.
                //    LinearF32 contract: Y[m, n] = X[m, k] × W[n, k]^T.
                //    gate[batch, I] = gathered[batch, hidden] × W1[I, hidden]^T
                //    Quantized path: dequant the per-expert weight raw bytes →
                //    F16 scratch → F32 scratch → LinearF32. F32 path: direct.
                ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream,
                    scratch.GatheredInput, batch, K: hidden, M: I,
                    weightF32: weights.GateProj[e],
                    weightQuant: weights.GateProj[e], weightQt: weights.GateProjQuantType,
                    dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                    gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                    outputF32: scratch.GateBatch, packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
                if (weights.GateExpsBiasF32 != 0)
                    kernels.LaunchMoeGateBiasAddF32(
                        scratch.GateBatch, weights.GateExpsBiasF32 + (nint)((long)e * I * sizeof(float)),
                        seqLen: batch, numExperts: I, stream);
                ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream,
                    scratch.GatheredInput, batch, K: hidden, M: I,
                    weightF32: weights.UpProj[e],
                    weightQuant: weights.UpProj[e], weightQt: weights.UpProjQuantType,
                    dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                    gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                    outputF32: scratch.UpBatch, packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
                if (weights.UpExpsBiasF32 != 0)
                    kernels.LaunchMoeGateBiasAddF32(
                        scratch.UpBatch, weights.UpExpsBiasF32 + (nint)((long)e * I * sizeof(float)),
                        seqLen: batch, numExperts: I, stream);
                // LoRA (#2108), as the CPU MoeSwiGluMlp: the delta joins the expert's gate / up GEMM output before SwiGLU, from the gathered input rows.
                if (lora is not null)
                {
                    lora.Apply(kernels, stream, e, "gate_proj", scratch.GatheredInput, scratch.GateBatch, batch);
                    lora.Apply(kernels, stream, e, "up_proj", scratch.GatheredInput, scratch.UpBatch, batch);
                }
            }
            else
            {
                // Grouped path: still need TokenIndices populated for the axpy.
                // For seqLen=1, every entry of bucketTokens is 0 (the only token).
                // We upload once via SingleTokenScratch so the axpy launcher (which
                // reads tokenIdx[0]) sees a valid slot.
                fixed (int* tp = bucketTokens)
                {
                    CudaDriverApi.cuMemcpyHtoD_v2(
                        scratch.TokenIndices + (nint)((long)start * sizeof(int)),
                        (nint)(tp + start),
                        (nuint)((long)batch * sizeof(int))).ThrowOnError();
                }
            }

            // 4. SwiGLU element-wise.
            //    Sources rebase into the K_active-laid-out gate/up buffers when
            //    grouped is active; otherwise they read the per-expert buffer at offset 0.
            if (weights.UseSwiGluOai)
            {
                if (!kernels.HasSwiGluOai)
                    throw new InvalidOperationException(
                        "MoE layer requires the gpt-oss clamped SwiGLU activation but " +
                        "swiglu_oai_f32 is not available. Recompile native/kernels/moe_ffn.cu to PTX.");
                kernels.LaunchSwiGLUOaiF32(
                    scratch.GateBatch + (nint)gateOff,
                    scratch.UpBatch + (nint)upOff,
                    scratch.SiluBatch,
                    I, batch,
                    DotLLM.Cpu.Kernels.MoeQuantSwiGluMlp.SwiGluOaiAlpha,
                    DotLLM.Cpu.Kernels.MoeQuantSwiGluMlp.SwiGluOaiLimit,
                    stream);
            }
            else
            {
                kernels.LaunchSwiGLUF32(
                    scratch.GateBatch + (nint)gateOff,
                    scratch.UpBatch + (nint)upOff,
                    scratch.SiluBatch,
                    I, batch, stream);
            }

            // 5. GEMM down.
            //    down[batch, hidden] = silu[batch, I] × W2[hidden, I]^T
            //    K=intermediate may not be 256-aligned (V2-Lite intermediate=1408)
            //    so down keeps using the dequant fallback. No grouped variant yet.
            //    The packed Q4_0 x Q8_1 projection (LFM2) stores each block sum d * sum(q) in F16, which overflows once a
            //    row's max|x| passes ~2047 (Flint's routed SwiGLU output reaches ~1.3e4). Mirror the CPU guard (#1158,
            //    llama.cpp build_amax_src1_f16): rows above 1024 are divided by a power of two and the output multiplied
            //    back, which is exact. The other quantized paths keep integer sums or F32 activations and need no guard.
            bool downRescale = packedQ4Projection is not null && weights.Precision == MoePrecision.Quantized
                && weights.DownProjQuantType == QuantizationType.Q4_0;
            if (downRescale)
            {
                kernels.LaunchMoePow2RescaleRows(scratch.SiluBatch, scratch.DownRowScale, batch, I, stream);
                if (DownRowScaleTap is { } tap) TapDownRowScale(tap, scratch.DownRowScale, batch, stream);
            }
            ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream,
                scratch.SiluBatch, batch, K: I, M: hidden,
                weightF32: weights.DownProj[e],
                weightQuant: weights.DownProj[e], weightQt: weights.DownProjQuantType,
                dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                outputF32: scratch.DownBatch, packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
            // LoRA (#2108): the down delta joins the expert's down GEMM output, from the SwiGLU output rows. With the packed Q4_0 down the rows were divided by a power of two (above), so
            // the delta (which reads the same divided rows) joins BEFORE the multiply back: the scale then applies to base and delta alike, exactly (#2210; the CPU twin is #2124 / #2130).
            if (!DownDeltaAfterRescaleMutant) lora?.Apply(kernels, stream, e, "down_proj", scratch.SiluBatch, scratch.DownBatch, batch);
            if (downRescale)
                kernels.LaunchMoeScaleRows(scratch.DownBatch, scratch.DownRowScale, batch, hidden, stream);
            if (DownDeltaAfterRescaleMutant) lora?.Apply(kernels, stream, e, "down_proj", scratch.SiluBatch, scratch.DownBatch, batch);   // test mutant: the pre-#2210 order (the delta joins AFTER the multiply back)
            if (weights.DownExpsBiasF32 != 0)
                kernels.LaunchMoeGateBiasAddF32(
                    scratch.DownBatch, weights.DownExpsBiasF32 + (nint)((long)e * hidden * sizeof(float)),
                    seqLen: batch, numExperts: hidden, stream);

            // 6. Per-slot axpy (group by slot to amortise weight lookups). See
            //    DispatchExpertAxpySlots for the slot-grouping strategy.
            DispatchExpertAxpySlots(
                outputF32, scratch.DownBatch, scratch.TopkWeight,
                scratch.TokenIndices, scratch.SingleTokenScratch,
                bucketTokens, bucketSlots, start, batch, hidden, K,
                kernels, stream);
        }

        // ── Step 8: shared-expert path (DeepSeek / Qwen1.5-MoE) ──
        RunSharedExperts(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, packedQ4Projection, lora);
    }

    /// <summary>
    /// Multi-token call of a CPU-expert layer with a GPU leg (#1202): experts <c>[0, split)</c> are streamed to the device
    /// and run there in waves while the CPU leg computes <c>[split, E)</c>; then the CPU part is added and the next CPU
    /// layer's first waves are prefetched. False when the layer should stay entirely on the CPU leg.
    /// </summary>
    private static bool TryRunHostLayerSplit(
        nint hiddenF32, nint outputF32, int seqLen, CudaMoeLayerWeights weights,
        DotLLM.Models.Architectures.MoeLayerWeights hostMoe, DotLLM.Models.Architectures.MoeLayerWeights? nextHostLayer,
        CudaMoeScratch scratch, nint cublasHandle, CudaKernels kernels, nint stream, CudaMoeHostExperts hostExperts,
        ReadOnlySpan<int> topkIdxHost, Action<nint, nint, nint, int, int, int, nint>? packedQ4Projection)
    {
        if (hostExperts.Stream is not { } gpu || !CanRunBucketed(seqLen, weights, kernels) || !kernels.HasMoeAddF16F32
            || weights.Precision != MoePrecision.Quantized || !gpu.EnsureRing())
            return false;

        int E = weights.NumExperts, K = weights.NumExpertsPerTok, total = seqLen * K, hidden = weights.HiddenSize;
        Span<int> all = stackalloc int[E + 1];
        all.Clear();
        foreach (int e in topkIdxHost[..total]) all[e + 1]++;
        for (int e = 0; e < E; e++) all[e + 1] += all[e];
        // #2292: the GPU set is a mask (by default the experts with the most rows), not an id prefix; prefetched experts stay on the GPU.
        int gpuCount = gpu.PlanMask(all, gpu.PrefetchedEnd(hostMoe));
        if (gpuCount == 0)
            return false;
        bool[] mask = gpu.GpuMask;
        int split = gpuCount;   // the next layer's prefetch takes as many experts as this layer streamed

        // The CPU leg's inputs came down with the top-k ids.
        int gpuAssign = 0;
        for (int e = 0; e < E; e++) if (mask[e]) gpuAssign += all[e + 1] - all[e];
        bool cpuPart = all[E] > gpuAssign;

        // #2292: the CPU leg starts first, on its own thread, so it runs while this thread submits the GPU waves (which block on the ring and
        // took as long as the CPU leg: back to back, the layer cost their sum). The sets are disjoint and the add comes after both, so the order
        // of submission cannot change a result. Off (DOTLLM_CUDA_CPU_MOE_OVERLAP=0): the old order, waves first.
        bool overlap = cpuPart && CudaMoeHostExperts.OverlapEnabled;
        bool lateBegin = overlap && CudaMoeHostExperts.TestOverlapMutant == CudaMoeHostExperts.OverlapMutant.BeginAfterWaves;   // test mutant: the serial order
        if (overlap && !lateBegin)
            hostExperts.BeginCompute(hostMoe, scratch.HostTopkIdx, total, seqLen, E, mask);
        try
        {
            if (CudaMoeHostExperts.TestGpuThrow) throw new InvalidOperationException("injected GPU-side failure");
            int[] offsets = PrepareBuckets(hiddenF32, seqLen, weights, scratch, kernels, stream, topkIdxHost, gpuMask: mask);
            // Waves over the GPU ids (ascending), WaveExperts at a time; the id range of a wave holds no other GPU expert, and the CPU's
            // experts in it have no rows here, so the range runs exactly the wave's experts.
            var ids = gpu.GpuIds;
            for (int w = 0; w < ids.Length; w += gpu.WaveExperts)
            {
                var waveIds = ids.Slice(w, Math.Min(gpu.WaveExperts, ids.Length - w));
                if (w == 0) CudaMoeHostExperts.Trace("wave-begin");
                int slot = gpu.BeginWave(hostMoe, waveIds, stream);
                RunBucketedExperts(waveIds[0], waveIds[^1] + 1, gpu.Gate, gpu.Up, gpu.Down, offsets, weights, scratch, cublasHandle, kernels,
                    stream, packedQ4Projection);
                gpu.EndWave(slot, stream);
            }
            kernels.LaunchMoeCombineBucketedF32(outputF32, scratch.DownBatch, scratch.TopkWeight,
                scratch.TokenIndices + (nint)((long)total * sizeof(int)), seqLen, hidden, K, stream);
            RunSharedExperts(hiddenF32, outputF32, seqLen, weights, scratch, cublasHandle, kernels, stream, packedQ4Projection);

            if (lateBegin)
                hostExperts.BeginCompute(hostMoe, scratch.HostTopkIdx, total, seqLen, E, mask);
            if (overlap)
            {
                var rows = hostExperts.EndCompute(out double legMs, out int assignments);
                gpu.ObserveCpu(legMs, assignments);
                gpu.AddCpuPart(rows, outputF32, kernels, stream);
            }
            else if (cpuPart)
            {
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                var rows = hostExperts.Compute(hostMoe, topkIdxHost, seqLen, E, out int assignments, gpuMask: mask);
                gpu.ObserveCpu(System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds, assignments);
                gpu.AddCpuPart(rows, outputF32, kernels, stream);
            }
        }
        finally
        {
            if (overlap && CudaMoeHostExperts.TestOverlapMutant != CudaMoeHostExperts.OverlapMutant.NoFinally)
            {
                CudaMoeHostExperts.Trace("abandon-join");
                hostExperts.AbandonCompute();
            }   // an exception on the GPU side must not leave the leg running over buffers the caller reuses
        }

        // Keep the link busy through the next layer's attention: its first waves go now (at most the ring, at most
        // this layer's GPU share).
        if (nextHostLayer is not null)
            gpu.Prefetch(nextHostLayer, split);
        return true;
    }

    /// <summary>
    /// The fully grouped Q4_1 decode tail (#1172): one SwiGLU over the <paramref name="kActive"/> expert rows, one grouped
    /// down GEMV (pointer slice 4) and one weighted combine (slot slice 5) into <paramref name="outputF32"/>.
    /// </summary>
    private static void LaunchGroupedDownQ4_1(nint outputF32, CudaMoeScratch scratch, CudaKernels kernels, nint stream,
        int kActive, int hidden, int I)
    {
        long perArrayBytes = (long)kActive * sizeof(long);
        kernels.LaunchSwiGLUF32(scratch.GateBatch, scratch.UpBatch, scratch.SiluBatch, I, kActive, stream);
        kernels.LaunchMoeGroupedGemvQ4_1F32PerExpertInput(
            scratch.SiluBatch, scratch.GroupedPtrArrays + (nint)(4 * perArrayBytes), scratch.DownBatch,
            hidden, I, kActive, stream);
        kernels.LaunchMoeWeightedRowsSum(
            outputF32, scratch.DownBatch, scratch.TopkWeight, scratch.GroupedPtrArrays + (nint)(5 * perArrayBytes),
            kActive, hidden, stream);
    }

    private static long s_deviceRoutedCalls;

    /// <summary>Layer calls served by the device-routed decode body (#1182), for tests.</summary>
    internal static long DeviceRoutedCalls => Interlocked.Read(ref s_deviceRoutedCalls);

    /// <summary>False keeps decode routing on the host (the device-routed body's reference, #1182; <c>DOTLLM_CUDA_MOE_DEVICE_ROUTING=0</c>).</summary>
    internal static bool DeviceRoutingEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_CUDA_MOE_DEVICE_ROUTING") != "0";

    /// <summary>
    /// True when a decode call can run the fully grouped Q4_1 body with device-built pointer arrays (#1182): the same
    /// conditions as the host-routed grouped body, plus the pointer-build kernel.
    /// </summary>
    private static bool CanRouteOnDevice(CudaMoeLayerWeights weights, CudaKernels kernels,
        Action<nint, nint, nint, int, int, int, nint>? packedQ4Projection)
        => DeviceRoutingEnabled && kernels.HasMoeBuildGroupedPtrs
            && weights.Precision == MoePrecision.Quantized
            && weights.NumExpertsPerTok <= CudaKernels.MoeCombineMaxTopK
            && (weights.HiddenSize % CudaKernels.MoeGroupedGemvKAlignment(weights.GateProjQuantType)) == 0
            && kernels.HasMoeGroupedGemv(weights.GateProjQuantType) && kernels.HasMoeGroupedGemv(weights.UpProjQuantType)
            && weights.GateProjQuantType == weights.UpProjQuantType
            && weights.GateExpsBiasF32 == 0 && weights.UpExpsBiasF32 == 0
            && weights.DownProjQuantType == QuantizationType.Q4_1 && kernels.HasQ4_1Gemm && kernels.HasMoeGroupedDownQ4_1
            && (weights.MoeIntermediateSize & 31) == 0 && weights.DownExpsBiasF32 == 0 && !weights.UseSwiGluOai
            && packedQ4Projection is null;

    /// <summary>
    /// Whether a single-token call of this layer can be captured into a CUDA graph (#1210): a resident layer must take the
    /// device-routed body (no host read-back), a CPU-expert layer the host-function CPU leg.
    /// </summary>
    internal static bool CanCaptureDecode(CudaMoeLayerWeights weights, CudaKernels kernels, bool hasHostLeg)
        => weights.Precision == MoePrecision.Quantized
            && (weights.HostExperts is not null ? hasHostLeg : CanRouteOnDevice(weights, kernels, null));

    /// <summary>Test hook: false runs multi-token calls through the per-expert loop (the bucketed body's reference).</summary>
    internal static bool BucketedEnabled { get; set; } = true;

    /// <summary>Test hook (#2349): experts per wave of a resident layer's bucketed body, as a streamed layer runs them; 0 (production) runs them in one.</summary>
    internal static int TestBucketWave { get; set; }

    /// <summary>
    /// True when a multi-token call can run the bucketed expert body (<see cref="PrepareBuckets"/> +
    /// <see cref="RunBucketedExperts"/> + one combine) instead of the per-expert loop with its per-expert host copies.
    /// </summary>
    private static bool CanRunBucketed(int seqLen, CudaMoeLayerWeights weights, CudaKernels kernels)
        => seqLen > 1 && BucketedEnabled && kernels.HasMoeCombineBucketed && weights.NumExpertsPerTok <= CudaKernels.MoeCombineMaxTopK
            && weights.Precision is MoePrecision.Quantized or MoePrecision.F32;

    /// <summary>
    /// Buckets the call's (token, slot) assignments by expert (ascending id, tokens in order), uploads the row-to-token
    /// map and the assignment-to-row map in one copy, and gathers every assignment's input row into
    /// <see cref="CudaMoeScratch.GatheredInput"/>. The stream must be idle on the scratch (the caller synchronised it
    /// to read the top-k ids). Only experts below <c>expertLimit</c> get rows (the rest run on the CPU leg).
    /// </summary>
    /// <returns>Row offsets per expert, <c>[numExperts + 1]</c>: expert <c>e</c> owns rows <c>[offsets[e], offsets[e + 1])</c>.</returns>
    /// <summary>Test mutant (#2292): <see cref="PrepareBuckets"/> buckets the experts the mask gives to the CPU instead of the GPU's.</summary>
    internal static bool TestBucketPolarityMutant { get; set; }

    private static unsafe int[] PrepareBuckets(nint hiddenF32, int seqLen, CudaMoeLayerWeights weights,
        CudaMoeScratch scratch, CudaKernels kernels, nint stream, ReadOnlySpan<int> topkIdx, int expertLimit = int.MaxValue,
        ReadOnlySpan<bool> gpuMask = default)
    {
        int E = weights.NumExperts, K = weights.NumExpertsPerTok, total = seqLen * K;
        int limit = Math.Min(E, expertLimit);
        bool masked = !gpuMask.IsEmpty;
        bool flip = masked && TestBucketPolarityMutant;
        var offsets = new int[E + 1];
        foreach (int e in topkIdx[..total])
            if (masked ? gpuMask[e] != flip : (uint)e < (uint)limit) offsets[e + 1]++;
        for (int e = 0; e < E; e++) offsets[e + 1] += offsets[e];

        // [rowToken (total) | assignmentRow (total)] in one upload; rows past offsets[E] stay unused.
        int[] map = System.Buffers.ArrayPool<int>.Shared.Rent(2 * total);
        try
        {
            Span<int> cursor = stackalloc int[E];
            offsets.AsSpan(0, E).CopyTo(cursor);
            for (int i = 0; i < total; i++)
            {
                int e = topkIdx[i];
                if (masked ? gpuMask[e] == flip : (uint)e >= (uint)limit) { map[total + i] = -1; continue; }
                int row = cursor[e]++;
                map[row] = i / K;
                map[total + i] = row;
            }
            fixed (int* mp = map)
                CudaDriverApi.cuMemcpyHtoD_v2(scratch.TokenIndices, (nint)mp, (nuint)(2L * total * sizeof(int))).ThrowOnError();
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(map);
        }

        kernels.LaunchMoeGatherTokenRowsF32(hiddenF32, scratch.GatheredInput, scratch.TokenIndices, offsets[E],
            weights.HiddenSize, stream);
        return offsets;
    }

    /// <summary>
    /// Runs experts <c>[eBegin, eEnd)</c> of the bucketed body: gate / up per expert on its rows of
    /// <see cref="CudaMoeScratch.GatheredInput"/>, one SwiGLU over the range's rows, down per expert into
    /// <see cref="CudaMoeScratch.DownBatch"/>. The per-expert math is the per-expert loop's, so the rows are identical.
    /// </summary>
    /// <param name="eBegin">First expert id.</param>
    /// <param name="eEnd">One past the last expert id.</param>
    /// <param name="gate">Gate weights indexed by expert id (device pointers; only the range is read).</param>
    /// <param name="up">Up weights indexed by expert id.</param>
    /// <param name="down">Down weights indexed by expert id.</param>
    /// <param name="offsets">Row offsets from <see cref="PrepareBuckets"/>.</param>
    /// <param name="weights">Layer weights (dims, quant types, biases).</param>
    /// <param name="scratch">Scratch.</param>
    /// <param name="cublasHandle">cuBLAS handle.</param>
    /// <param name="kernels">Kernels.</param>
    /// <param name="stream">Stream.</param>
    /// <param name="packedQ4Projection">Packed Q4_0 projection (LFM2), or null.</param>
    private static void RunBucketedExperts(int eBegin, int eEnd, ReadOnlySpan<nint> gate, ReadOnlySpan<nint> up,
        ReadOnlySpan<nint> down, int[] offsets, CudaMoeLayerWeights weights, CudaMoeScratch scratch, nint cublasHandle,
        CudaKernels kernels, nint stream, Action<nint, nint, nint, int, int, int, nint>? packedQ4Projection)
    {
        int hidden = weights.HiddenSize, I = weights.MoeIntermediateSize;
        int rowBegin = offsets[eBegin], rows = offsets[eEnd] - rowBegin;
        if (rows == 0) return;
        long iBytes = (long)I * sizeof(float), hBytes = (long)hidden * sizeof(float);

        // #2292: K-quant / IQ4_XS experts read their blocks in place on int8 tensor cores instead of the per-expert widen fallback.
        // The scratch row capacity is checked here, before any launch is queued: an expert with more rows than the scratch holds takes the widen path whole.
        Span<bool> handledGateUp = stackalloc bool[eEnd - eBegin];
        Span<bool> handledDown = stackalloc bool[eEnd - eBegin];
        bool mmqGateUp = packedQ4Projection is null && weights.GateExpsBiasF32 == 0 && weights.UpExpsBiasF32 == 0
            && CanMmq(weights, kernels, weights.GateProjQuantType, I, hidden, scratch) && CanMmq(weights, kernels, weights.UpProjQuantType, I, hidden, scratch)
            && MmqRowsFit(offsets, eBegin, eEnd, scratch.MmqRowsFor(hidden));
        if (mmqGateUp)
            RunMmqProjection(eBegin, eEnd, offsets, scratch.GatheredInput, hidden,
                weights.GateProjQuantType, gate, scratch.GateBatch, weights.UpProjQuantType, up, scratch.UpBatch, I, scratch, kernels, stream, handledGateUp);

        for (int e = eBegin; e < eEnd; e++)
        {
            int start = offsets[e], batch = offsets[e + 1] - start;
            if (batch == 0 || (mmqGateUp && handledGateUp[e - eBegin])) continue;
            nint x = scratch.GatheredInput + (nint)(start * hBytes);
            ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream, x, batch, K: hidden, M: I,
                weightF32: gate[e], weightQuant: gate[e], weightQt: weights.GateProjQuantType,
                dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                outputF32: scratch.GateBatch + (nint)(start * iBytes), packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
            if (weights.GateExpsBiasF32 != 0)
                kernels.LaunchMoeGateBiasAddF32(scratch.GateBatch + (nint)(start * iBytes),
                    weights.GateExpsBiasF32 + (nint)(e * iBytes), seqLen: batch, numExperts: I, stream);
            ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream, x, batch, K: hidden, M: I,
                weightF32: up[e], weightQuant: up[e], weightQt: weights.UpProjQuantType,
                dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                outputF32: scratch.UpBatch + (nint)(start * iBytes), packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
            if (weights.UpExpsBiasF32 != 0)
                kernels.LaunchMoeGateBiasAddF32(scratch.UpBatch + (nint)(start * iBytes),
                    weights.UpExpsBiasF32 + (nint)(e * iBytes), seqLen: batch, numExperts: I, stream);
        }

        nint g = scratch.GateBatch + (nint)(rowBegin * iBytes), u = scratch.UpBatch + (nint)(rowBegin * iBytes);
        nint silu = scratch.SiluBatch + (nint)(rowBegin * iBytes);
        if (weights.UseSwiGluOai)
        {
            if (!kernels.HasSwiGluOai)
                throw new InvalidOperationException(
                    "MoE layer requires the gpt-oss clamped SwiGLU activation but swiglu_oai_f32 is not available. " +
                    "Recompile native/kernels/moe_ffn.cu to PTX.");
            kernels.LaunchSwiGLUOaiF32(g, u, silu, I, rows,
                DotLLM.Cpu.Kernels.MoeQuantSwiGluMlp.SwiGluOaiAlpha, DotLLM.Cpu.Kernels.MoeQuantSwiGluMlp.SwiGluOaiLimit, stream);
        }
        else
        {
            kernels.LaunchSwiGLUF32(g, u, silu, I, rows, stream);
        }

        // Same F16 block-sum guard as the per-expert loop (packed Q4_0 x Q8_1 down projection); it is per row, so one
        // launch covers the range.
        bool downRescale = packedQ4Projection is not null && weights.Precision == MoePrecision.Quantized
            && weights.DownProjQuantType == QuantizationType.Q4_0;
        nint rowScale = scratch.DownRowScale + (nint)((long)rowBegin * sizeof(float));
        if (downRescale)
            kernels.LaunchMoePow2RescaleRows(silu, rowScale, rows, I, stream);
        bool mmqDown = !downRescale && packedQ4Projection is null && weights.DownExpsBiasF32 == 0 && CanMmq(weights, kernels, weights.DownProjQuantType, hidden, I, scratch)
            && MmqRowsFit(offsets, eBegin, eEnd, scratch.MmqRowsFor(I));
        if (mmqDown)
            RunMmqProjection(eBegin, eEnd, offsets, scratch.SiluBatch, I, weights.DownProjQuantType, down, scratch.DownBatch,
                default, default, 0, hidden, scratch, kernels, stream, handledDown);
        for (int e = eBegin; e < eEnd; e++)
        {
            int start = offsets[e], batch = offsets[e + 1] - start;
            if (batch == 0 || (mmqDown && handledDown[e - eBegin])) continue;
            nint y = scratch.DownBatch + (nint)(start * hBytes);
            ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream,
                scratch.SiluBatch + (nint)(start * iBytes), batch, K: I, M: hidden,
                weightF32: down[e], weightQuant: down[e], weightQt: weights.DownProjQuantType,
                dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                outputF32: y, packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
            if (weights.DownExpsBiasF32 != 0)
                kernels.LaunchMoeGateBiasAddF32(y, weights.DownExpsBiasF32 + (nint)(e * hBytes),
                    seqLen: batch, numExperts: hidden, stream);
        }
        if (downRescale)
            kernels.LaunchMoeScaleRows(scratch.DownBatch + (nint)(rowBegin * hBytes), rowScale, rows, hidden, stream);
    }

    /// <summary>Adds the layer's shared expert(s) (DeepSeek / Qwen1.5-MoE / Flint) to <paramref name="outputF32"/>.</summary>
    private static void RunSharedExperts(
        nint hiddenF32, nint outputF32, int seqLen, CudaMoeLayerWeights weights,
        CudaMoeScratch scratch, nint cublasHandle, CudaKernels kernels, nint stream,
        Action<nint, nint, nint, int, int, int, nint>? packedQ4Projection, CudaMoeLoraHook? lora = null)
    {
        int hidden = weights.HiddenSize;
        if (weights.NumSharedExperts > 0 && weights.SharedIntermediateSize > 0)
        {
            int sI = weights.SharedIntermediateSize;
            // Shared-expert LoRA (#2143): one shared expert uses mlp.shared_expert.*; several use the fused mlp.shared_experts.* sites (width n*sI, expert k = slice k). The gate vector stays single-expert.
            int nShared = weights.NumSharedExperts;
            bool multi = nShared > 1;
            string gateSite = multi ? "mlp.shared_experts.gate_proj" : "mlp.shared_expert.gate_proj";
            string upSite = multi ? "mlp.shared_experts.up_proj" : "mlp.shared_expert.up_proj";
            string downSite = multi ? "mlp.shared_experts.down_proj" : "mlp.shared_expert.down_proj";
            // Compute sigmoid scale once per token if Qwen1.5-MoE shared_expert_gate.
            bool hasGate = weights.SharedExpertGate != 0;
            if (hasGate)
            {
                if (lora is not null && !multi && lora.Targets("mlp.shared_expert_gate"))
                {
                    // The gate vector's LoRA delta (hidden -> 1) joins the LOGIT before the sigmoid. The fused logit+sigmoid kernel cannot take a delta, so while the adapter targets this site the
                    // logit is a plain GEMV, the delta is added to it and an in-place sigmoid turns it into the scale (same values as the fused kernel up to summation order).
                    CudaGemm.LinearF32(cublasHandle, hiddenF32, weights.SharedExpertGate, scratch.SharedScale, seqLen, hidden, 1, stream);
                    bool afterSigmoid = lora.Mutation == CudaMoeLoraHook.Mutant.GateAfterSigmoid;   // test mutant: the delta joins the scale, not the logit
                    if (!afterSigmoid) lora.ApplySite(kernels, stream, "mlp.shared_expert_gate", hiddenF32, scratch.SharedScale, seqLen);
                    kernels.LaunchSigmoidF32(scratch.SharedScale, seqLen, stream);
                    if (afterSigmoid) lora.ApplySite(kernels, stream, "mlp.shared_expert_gate", hiddenF32, scratch.SharedScale, seqLen);
                }
                else
                {
                    kernels.LaunchMoeSigmoidLogitF32(
                        hiddenF32, weights.SharedExpertGate, scratch.SharedScale,
                        seqLen, hidden, stream);
                }
            }

            for (int s = 0; s < weights.NumSharedExperts; s++)
            {
                ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream,
                    hiddenF32, seqLen, K: hidden, M: sI,
                    weightF32: weights.SharedGateProj[s],
                    weightQuant: weights.SharedGateProj[s], weightQt: weights.SharedGateProjQuantType,
                    dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                    outputF32: scratch.SharedGateBatch, packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
                ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream,
                    hiddenF32, seqLen, K: hidden, M: sI,
                    weightF32: weights.SharedUpProj[s],
                    weightQuant: weights.SharedUpProj[s], weightQt: weights.SharedUpProjQuantType,
                    dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                    outputF32: scratch.SharedUpBatch, packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
                if (multi)
                {
                    lora?.ApplySiteOutputSlice(kernels, stream, gateSite, hiddenF32, scratch.SharedGateBatch, seqLen, s, nShared, sI);
                    lora?.ApplySiteOutputSlice(kernels, stream, upSite, hiddenF32, scratch.SharedUpBatch, seqLen, s, nShared, sI);
                }
                else
                {
                    lora?.ApplySite(kernels, stream, gateSite, hiddenF32, scratch.SharedGateBatch, seqLen);   // after the projection, before SwiGLU
                    lora?.ApplySite(kernels, stream, upSite, hiddenF32, scratch.SharedUpBatch, seqLen);
                    // The HF DeepSeek spelling of the same fused MLP (the loader fused n_shared experts into this one): an adapter carries one spelling, the other is a no-op.
                    lora?.ApplySite(kernels, stream, "mlp.shared_experts.gate_proj", hiddenF32, scratch.SharedGateBatch, seqLen);
                    lora?.ApplySite(kernels, stream, "mlp.shared_experts.up_proj", hiddenF32, scratch.SharedUpBatch, seqLen);
                }
                kernels.LaunchSwiGLUF32(
                    scratch.SharedGateBatch, scratch.SharedUpBatch, scratch.SharedSiluBatch,
                    sI, seqLen, stream);
                ProjectF32OrQuant(weights.Precision, cublasHandle, kernels, stream,
                    scratch.SharedSiluBatch, seqLen, K: sI, M: hidden,
                    weightF32: weights.SharedDownProj[s],
                    weightQuant: weights.SharedDownProj[s], weightQt: weights.SharedDownProjQuantType,
                    dequantF16: scratch.DequantF16, dequantF32: scratch.DequantF32,
                gemvInputF16: scratch.GemvInputF16, gemvOutputF16: scratch.GemvOutputF16,
                    outputF32: scratch.SharedDownBatch, packedQ4Projection: packedQ4Projection, mmqScratch: scratch);
                if (!multi)
                {
                    lora?.ApplySite(kernels, stream, downSite, scratch.SharedSiluBatch, scratch.SharedDownBatch, seqLen);   // before the sigmoid shared-expert gate scales the row
                    lora?.ApplySite(kernels, stream, "mlp.shared_experts.down_proj", scratch.SharedSiluBatch, scratch.SharedDownBatch, seqLen);
                }
                else
                    lora?.ApplySiteInputSlice(kernels, stream, downSite, scratch.SharedSiluBatch, scratch.SharedDownBatch, seqLen, s, nShared, sI);   // expert s's own input-column block of the fused down factor, on its own down output

                if (hasGate)
                {
                    kernels.LaunchMoeAxpyScaledPerTokenF32(
                        outputF32, scratch.SharedDownBatch, scratch.SharedScale,
                        seqLen, hidden, stream);
                }
                else
                {
                    kernels.LaunchMoeAxpyUnweightedF32(
                        outputF32, scratch.SharedDownBatch, seqLen, hidden, stream);
                }
            }

        }
    }


    /// <summary>
    /// Per-(expert, slot) weighted accumulation into <paramref name="outputF32"/>, extracted
    /// from the routed-expert loop so both the F32/Quantized <see cref="Forward"/> path and
    /// <see cref="ForwardBitNetI2S"/> (issue #246) share one implementation. Groups by slot
    /// (typical <c>K</c> is small — 2..8) to amortise weight lookups: when every assignment in
    /// this expert's bucket shares one slot (the common case for decode, or sparse routing),
    /// one launch does the whole batch; otherwise falls back to per-row axpys for the mixed-
    /// slot case (rare, a correctness safety net rather than the expected hot path).
    /// </summary>
    private static unsafe void DispatchExpertAxpySlots(
        nint outputF32, nint downBatch, nint topkWeight,
        nint tokenIndices, nint singleTokenScratch,
        int[] bucketTokens, int[] bucketSlots,
        int start, int batch, int hidden, int K,
        CudaKernels kernels, nint stream)
    {
        for (int slot = 0; slot < K; slot++)
        {
            // Count + collect bucket rows for this (expert, slot).
            int slotBatchCount = 0;
            for (int b = 0; b < batch; b++)
                if (bucketSlots[start + b] == slot) slotBatchCount++;
            if (slotBatchCount == 0) continue;

            if (slotBatchCount == batch)
            {
                // All assignments in this expert's bucket share the same
                // slot — issue the axpy directly, no second-level
                // bucketing needed. Common for decode (seqLen=1) and
                // for sparse routing patterns.
                kernels.LaunchMoeAxpyScaledRowF32(
                    outputF32, downBatch,
                    topkWeight,
                    tokenIndices + (nint)((long)start * sizeof(int)),
                    batch, hidden, K, slot, stream);
            }
            else
            {
                // Mixed slots in this expert's bucket. Build a per-slot
                // sub-bucket of (down_row_index, token_id) pairs:
                //   subTokens[k] = bucketTokens[start + b]   (the dst token)
                //   subDownRows[k] = b                       (the row in DownBatch)
                // Then we need to gather down[subDownRows] into a sub-batch
                // before the axpy. To keep Phase 1 simple, we issue per-
                // row axpys for the mixed-slot case (very rare for K≥2 if
                // routing has any token spread, but a safety net for
                // adversarial inputs).
                for (int b = 0; b < batch; b++)
                {
                    if (bucketSlots[start + b] != slot) continue;
                    int tokenId = bucketTokens[start + b];
                    // Upload single (tokenId) ⇒ TokenIndices scratch slot.
                    // Use the synchronous HtoD here so the source stack
                    // local can be safely overwritten on the next loop
                    // iteration. Async HtoD from non-pinned host memory
                    // would also serialise via the driver staging buffer
                    // but the sync variant makes the contract obvious.
                    CudaDriverApi.cuMemcpyHtoD_v2(
                        singleTokenScratch,
                        (nint)(&tokenId), sizeof(int)).ThrowOnError();
                    // Issue an axpy for the single down row at index b.
                    kernels.LaunchMoeAxpyScaledRowF32(
                        outputF32,
                        downBatch + (nint)((long)b * hidden * sizeof(float)),
                        topkWeight,
                        singleTokenScratch,
                        1, hidden, K, slot, stream);
                }
            }
        }
    }

    /// <summary>
    /// BitNet-ternary (I2_S) routed-expert MoE forward (issue #246) — the GPU port of
    /// <c>DotLLM.Cpu.Kernels.MoeSwiGluMlp.ExecuteBitNetMoe</c>. Shares the router GEMV +
    /// softmax/top-k + host-side bucketing strategy with <see cref="Forward"/> (steps 1-6
    /// below mirror it exactly, plus an additive router-bias step BitNet/identity-MoTE
    /// needs and the F32 path doesn't), but the per-expert body differs in three numerically
    /// load-bearing ways — see <see cref="MoePrecision.BitNetI2S"/>:
    /// <list type="number">
    ///   <item>Experts are ternary I2_S. Decode (seqLen=1) dispatches through
    ///     <see cref="CudaKernels.LaunchI2_SGemvF32In"/> — a single-row GEMV, since batch is always
    ///     1 per touched expert. Prefill (seqLen&gt;1, multiple tokens routed to the same expert)
    ///     originally issued one GEMV LAUNCH PER ROW (issue #246 scope note) — that re-decoded the
    ///     whole weight matrix once per token. Issue #250 added
    ///     <see cref="CudaKernels.LaunchI2_SGemmF32In"/>, a real batched GEMM that decodes each
    ///     weight row ONCE and reuses it across every routed token (the same unpack-once-reuse
    ///     strategy as the CPU GEMM oracle's <c>GemmI2_SRows</c>/<c>GemmI2_SW2A8Rows</c>); gated on
    ///     <see cref="CudaKernels.HasI2SBatchedGemm"/> with the original per-row loop kept as a
    ///     fallback for stale PTX.</item>
    ///   <item>The gate non-linearity is relu² (<see cref="CudaKernels.LaunchReLU2GLUF32"/>),
    ///     not SiLU.</item>
    ///   <item>A per-expert BitNet FFN Sub-LN (<see cref="CudaKernels.LaunchRmsNormF32"/> with
    ///     <see cref="CudaMoeLayerWeights.ExpertFfnSubNormF32"/>) is applied to the gated
    ///     intermediate before <c>down_proj</c>. RMSNorm is a per-row-independent op, so calling
    ///     the existing kernel once per touched-expert batch (with that expert's Sub-LN weight
    ///     and <c>rows = batch</c>) needs no new kernel — verified in-place-safe by reading
    ///     <c>rmsnorm_f32.cu</c>: pass 1 fully reduces sum-of-squares over the (still
    ///     untouched) input before pass 2 reads-then-writes each element exactly once.</item>
    /// </list>
    /// </summary>
    /// <remarks>
    /// <b>Design deviation from the issue's suggested per-expert scale-attach mechanism.</b>
    /// The issue anticipated a <c>pq2_0_repack.cu</c>-style device kernel to reconcile
    /// <see cref="CudaKernels.LaunchI2_SGemvF32In"/>'s single-trailing-scale-per-tensor
    /// contract with the CPU bundle's separate per-expert scale array. This turned out to need
    /// no device kernel at all — see <see cref="CudaMoeWeightsLoader.LoadLayerBitNetI2S"/>'s
    /// remarks for why a load-time two-copy upload (payload + scale into one pre-sized device
    /// buffer) suffices; PQ2_0's repack kernel solves a different problem (byte-level
    /// re-interleaving for coalescing), not "attach a scalar to a slice".
    /// </remarks>
    private static unsafe void ForwardBitNetI2S(
        nint hiddenF32, nint outputF32,
        int seqLen,
        CudaMoeLayerWeights weights,
        CudaMoeScratch scratch, nint cublasHandle, CudaKernels kernels, nint stream,
        bool? forceUseI2SBatchedGemm = null, CudaMoeLoraHook? lora = null)
    {
        if (!kernels.HasBitNetMoeKernels)
            throw new InvalidOperationException(
                "BitNet-MoE CUDA kernels not available (I2_S GEMV / relu²GLU / RMSNorm F32 / "
              + "shared MoE orchestration kernels). Recompile native/kernels/{i2_s_gemv,"
              + "swiglu_f32,rmsnorm_f32,moe_ffn}.cu to PTX.");
        if (weights.GateBiasF32 != 0 && !kernels.HasMoeGateBiasAdd)
            throw new InvalidOperationException(
                "MoE layer has a router bias but moe_gate_bias_add_f32 is not available. "
              + "Recompile native/kernels/moe_ffn.cu to PTX.");

        int hidden = weights.HiddenSize;
        int E = weights.NumExperts;
        int K = weights.NumExpertsPerTok;
        int I = weights.MoeIntermediateSize;
        int totalAssign = seqLen * K;

        // I2_S's aligned GEMV kernels require k % 128 == 0 (see i2_s_gemv.cu) — the same
        // invariant the CPU oracle documents ("hiddenSize/intermediateSize a multiple of
        // 128"). No ragged fallback wired here (explicitly out of scope for this pass — see
        // LaunchI2_SGemvF32InRagged for the CPU-parity twin if a non-128-aligned BitNet-MoE
        // checkpoint ever surfaces).
        if ((hidden % 128) != 0 || (I % 128) != 0)
            throw new InvalidOperationException(
                $"BitNet-MoE CUDA forward requires hiddenSize ({hidden}) and moeIntermediateSize "
              + $"({I}) to be multiples of 128 (I2_S block size). Ragged-K is not wired for the "
              + "MoE path yet — see CudaKernels.LaunchI2_SGemvF32InRagged for the dense twin.");

        scratch.EnsureCapacity(seqLen, weights);

        // ── Step 1: clear output ──
        kernels.LaunchMoeZeroF32(outputF32, seqLen * hidden, stream);

        // ── Step 2: routing GEMV — logits[seqLen, numExperts] = hidden @ router^T ──
        // Router stays F32 (small: numExperts × hidden floats) — same cuBLAS LinearF32 path
        // as the F32/Quantized MoE forward.
        CudaGemm.LinearF32(
            cublasHandle, hiddenF32, weights.Router, scratch.Logits,
            seqLen, hidden, E, stream);

        // ── Step 2a: router LoRA (#2143), on the raw logits BEFORE the router bias and the top-k (CPU: Route(routerLora)). ──
        if (lora?.Mutation != CudaMoeLoraHook.Mutant.RouterAfterTopk)
            lora?.ApplySite(kernels, stream, "mlp.gate", hiddenF32, scratch.Logits, seqLen);

        // ── Step 2b: additive router bias (identity-MoTE / Qwen3 aux-loss-free routing) ──
        // MUST run before softmax/top-k — mirrors MoeSwiGluMlp.Route's CPU ordering exactly
        // (bias shifts both the top-k argmax AND the softmax probabilities feeding assignWeight).
        if (weights.GateBiasF32 != 0)
            kernels.LaunchMoeGateBiasAddF32(scratch.Logits, weights.GateBiasF32, seqLen, E, stream);

        // ── Step 3: per-token softmax + top-k selection → device buffers ──
        kernels.LaunchMoeSoftmaxTopk(
            scratch.Logits, scratch.TopkIdx, scratch.TopkWeight,
            seqLen, E, K, stream);

        // ── Step 4: optional renorm of top-k weights ──
        if (weights.NormTopKProb)
            kernels.LaunchMoeRenormTopk(scratch.TopkWeight, seqLen, K, stream);
        if (lora?.Mutation == CudaMoeLoraHook.Mutant.RouterAfterTopk)
            lora.ApplySite(kernels, stream, "mlp.gate", hiddenF32, scratch.Logits, seqLen);

        // ── Step 5: download top-k indices to host for per-expert bucketing (same strategy
        // as Forward — see its Step 5/6 comments for the full rationale). ──
        CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();

        int[] topkIdxHost = new int[totalAssign];
        fixed (int* p = topkIdxHost)
            CudaDriverApi.cuMemcpyDtoH_v2(
                (nint)p, scratch.TopkIdx,
                (nuint)((long)totalAssign * sizeof(int))).ThrowOnError();

        RoutingTap?.Invoke(topkIdxHost);   // test seam: the selected experts (the stream is already synchronised), null in production

        Span<int> counts = stackalloc int[E];
        counts.Clear();
        for (int i = 0; i < totalAssign; i++)
        {
            int e = topkIdxHost[i];
            if ((uint)e < (uint)E) counts[e]++;
        }

        Span<int> offsets = stackalloc int[E + 1];
        int running = 0;
        for (int e = 0; e < E; e++)
        {
            offsets[e] = running;
            running += counts[e];
        }
        offsets[E] = running;

        int[] bucketTokens = new int[totalAssign];
        int[] bucketSlots = new int[totalAssign];
        Span<int> cursor = stackalloc int[E];
        for (int e = 0; e < E; e++) cursor[e] = offsets[e];
        for (int t = 0; t < seqLen; t++)
        {
            for (int slot = 0; slot < K; slot++)
            {
                int e = topkIdxHost[t * K + slot];
                if ((uint)e >= (uint)E) continue;
                int pos = cursor[e]++;
                bucketTokens[pos] = t;
                bucketSlots[pos] = slot;
            }
        }

        // ── Step 6: per-expert body — down( ffn_sub_norm( relu²(gate(x)) * up(x) ) ) ──
        for (int e = 0; e < E; e++)
        {
            int batch = counts[e];
            if (batch == 0) continue;
            int start = offsets[e];

            // 1. Upload this expert's bucketTokens slice + gather hidden rows (identical to
            //    the F32/Quantized path's steps 1-2).
            fixed (int* tp = bucketTokens)
            {
                CudaDriverApi.cuMemcpyHtoD_v2(
                    scratch.TokenIndices + (nint)((long)start * sizeof(int)),
                    (nint)(tp + start),
                    (nuint)((long)batch * sizeof(int))).ThrowOnError();
            }
            kernels.LaunchMoeGatherTokenRowsF32(
                hiddenF32, scratch.GatheredInput,
                scratch.TokenIndices + (nint)((long)start * sizeof(int)),
                batch, hidden, stream);

            // 2. gate / up projections: ternary I2_S. Batched GEMM (issue #250) decodes each
            //    weight row ONCE and reuses it across all `batch` tokens routed to this expert —
            //    the original per-row-GEMV-call loop (issue #246 scope note) re-decoded the whole
            //    weight matrix once PER TOKEN, which only mattered for prefill (decode is batch=1
            //    either way, and LaunchI2_SGemmF32In itself degrades batch=1 to the GEMV call).
            long hiddenRowBytes = (long)hidden * sizeof(float);
            long iRowBytes = (long)I * sizeof(float);
            bool useBatchedGemm = (forceUseI2SBatchedGemm ?? UseI2SBatchedGemm) && kernels.HasI2SBatchedGemm;
            if (useBatchedGemm)
            {
                kernels.LaunchI2_SGemmF32In(
                    weights.GateProj[e], scratch.GatheredInput, scratch.GateBatch,
                    n: I, k: hidden, numTokens: batch, stream);
                kernels.LaunchI2_SGemmF32In(
                    weights.UpProj[e], scratch.GatheredInput, scratch.UpBatch,
                    n: I, k: hidden, numTokens: batch, stream);
            }
            else
            {
                for (int b = 0; b < batch; b++)
                {
                    nint xRow = scratch.GatheredInput + (nint)((long)b * hiddenRowBytes);
                    kernels.LaunchI2_SGemvF32In(
                        weights.GateProj[e], xRow, scratch.GateBatch + (nint)((long)b * iRowBytes),
                        n: I, k: hidden, stream);
                    kernels.LaunchI2_SGemvF32In(
                        weights.UpProj[e], xRow, scratch.UpBatch + (nint)((long)b * iRowBytes),
                        n: I, k: hidden, stream);
                }
            }

            // 2b. Routed-expert LoRA (#2143): the delta joins the (absmean-scaled) ternary projection outputs, before relu²·GLU and the Sub-LN (llama.cpp build_lora_mm_id).
            bool deltaAfterActivation = lora?.Mutation == CudaMoeLoraHook.Mutant.DeltaAfterActivation;   // test mutant: the delta lands on the activation output instead
            if (!deltaAfterActivation)
            {
                lora?.Apply(kernels, stream, e, "gate_proj", scratch.GatheredInput, scratch.GateBatch, batch);
                lora?.Apply(kernels, stream, e, "up_proj", scratch.GatheredInput, scratch.UpBatch, batch);
            }

            // 3. inter = ffn_sub_norm_e( relu²(gate) * up ). relu²·GLU is elementwise over the
            //    whole [batch, I] block in one launch (same shape as LaunchSwiGLUF32); the
            //    per-expert Sub-LN is RMSNorm — per-row-independent, so one call over
            //    rows=batch with this expert's Sub-LN weight covers the whole bucket, in-place.
            kernels.LaunchReLU2GLUF32(scratch.GateBatch, scratch.UpBatch, scratch.SiluBatch, I, batch, stream);
            if (deltaAfterActivation)
            {
                lora!.Apply(kernels, stream, e, "gate_proj", scratch.GatheredInput, scratch.SiluBatch, batch);
                lora.Apply(kernels, stream, e, "up_proj", scratch.GatheredInput, scratch.SiluBatch, batch);
            }
            kernels.LaunchRmsNormF32(
                scratch.SiluBatch, weights.ExpertFfnSubNormF32[e], scratch.SiluBatch,
                I, weights.RmsEps, batch, stream);

            // 4. down projection: ternary I2_S (same batched-GEMM-vs-per-row-loop choice as
            //    gate/up above).
            if (useBatchedGemm)
            {
                kernels.LaunchI2_SGemmF32In(
                    weights.DownProj[e], scratch.SiluBatch, scratch.DownBatch,
                    n: hidden, k: I, numTokens: batch, stream);
            }
            else
            {
                for (int b = 0; b < batch; b++)
                {
                    kernels.LaunchI2_SGemvF32In(
                        weights.DownProj[e],
                        scratch.SiluBatch + (nint)((long)b * iRowBytes),
                        scratch.DownBatch + (nint)((long)b * hiddenRowBytes),
                        n: hidden, k: I, stream);
                }
            }

            lora?.Apply(kernels, stream, e, "down_proj", scratch.SiluBatch, scratch.DownBatch, batch);   // #2143: on the down output, before the router weight scales the row

            // 5. Per-slot weighted axpy into output — shared with the F32/Quantized path.
            DispatchExpertAxpySlots(
                outputF32, scratch.DownBatch, scratch.TopkWeight,
                scratch.TokenIndices, scratch.SingleTokenScratch,
                bucketTokens, bucketSlots, start, batch, hidden, K,
                kernels, stream);
        }
    }

    /// <summary>How an expert projection ran (#2292 coverage counters).</summary>
    internal enum ProjectionPath
    {
        /// <summary>One-row quantized GEMV (F16 activations).</summary>
        Gemv,
        /// <summary>Multi-row kernel reading the quantized blocks in place (Q4_1 GEMM, packed Q4_0, the K-quant / IQ4_XS MMQ).</summary>
        InPlace,
        /// <summary>Dequant to F16, widen to F32, cuBLAS F32 GEMM: a rule-2 expansion.</summary>
        Widen,
    }

    private static readonly long[] s_projectionCounts = new long[256 * 3];

    internal static void CountProjection(QuantizationType qt, ProjectionPath path)
        => Interlocked.Increment(ref s_projectionCounts[(((int)qt) & 255) * 3 + (int)path]);

    /// <summary>Expert projections run so far, process-wide (or since <paramref name="since"/>, a <see cref="ProjectionSnapshot"/>), for <paramref name="qt"/> on <paramref name="path"/> (test observable).</summary>
    internal static long ProjectionCount(QuantizationType qt, ProjectionPath path, long[]? since = null)
    {
        int i = (((int)qt) & 255) * 3 + (int)path;
        return Interlocked.Read(ref s_projectionCounts[i]) - (since is null ? 0 : since[i]);
    }

    /// <summary>A copy of every counter, to measure one test's projections as a difference (the counters are process-wide).</summary>
    internal static long[] ProjectionSnapshot()
    {
        var c = new long[s_projectionCounts.Length];
        for (int i = 0; i < c.Length; i++) c[i] = Interlocked.Read(ref s_projectionCounts[i]);
        return c;
    }

    /// <summary>Every non-zero (type, path) count, process-wide or since <paramref name="since"/>, e.g. <c>Q4_K:InPlace=1234 IQ4_XS:Widen=12</c>; for logs.</summary>
    internal static string ProjectionSummary(long[]? since = null)
    {
        var parts = new List<string>();
        foreach (QuantizationType qt in Enum.GetValues<QuantizationType>().Distinct())
            foreach (ProjectionPath path in Enum.GetValues<ProjectionPath>())
            {
                long n = ProjectionCount(qt, path, since);
                if (n > 0) parts.Add($"{qt}:{path}={n}");
            }
        return parts.Count == 0 ? "none" : string.Join(' ', parts.Distinct());
    }

    /// <summary>Experts with fewer rows keep the one-row GEMV even when the MMQ applies (a 32-token tile for one row is mostly padding).</summary>
    private const int MmqMinRows = 2;

    /// <summary>True when experts of <paramref name="qt"/> with contraction length <paramref name="k"/> can take the in-place MMQ (#2292).</summary>
    private static bool CanMmq(CudaMoeLayerWeights weights, CudaKernels kernels, QuantizationType qt, int m, int k, CudaMoeScratch scratch)
        => CanMmq(weights.Precision, kernels, qt, m, k, scratch);

    /// <summary>The kernel tiles M by 64 output rows and K by 256-value superblocks (no tail handling), so both must divide exactly.</summary>
    private static bool CanMmq(MoePrecision precision, CudaKernels kernels, QuantizationType qt, int m, int k, CudaMoeScratch scratch)
        => precision == MoePrecision.Quantized && kernels.HasMoeMmq(qt) && CudaKernels.MoeMmqShapeOk(m, k) && scratch.MmqScratch != 0;

    /// <summary>True when no expert of <c>[eBegin, eEnd)</c> has more rows than the MMQ scratch holds (<paramref name="rowCap"/>).</summary>
    internal static bool MmqRowsFit(int[] offsets, int eBegin, int eEnd, int rowCap)
    {
        for (int e = eBegin; e < eEnd; e++)
            if (offsets[e + 1] - offsets[e] > rowCap) return false;
        return true;
    }

    /// <summary>
    /// Plans one MMQ group starting at expert <paramref name="e"/> (advanced past the group): the experts that will share one launch, written to <paramref name="ids"/>.
    /// A group is a run of consecutive experts, because the kernel takes the rows of its experts as one contiguous range split at <c>RowStart</c>: a one-row expert
    /// that sits between two members therefore has to be a member too, or its row would be computed with its neighbour's weights. Such experts, and every other member,
    /// are marked in <paramref name="handled"/> (index <c>expert - eBegin</c>), so the per-expert loops that follow skip exactly the experts the MMQ computed and never
    /// rely on overwriting a wrong result. Experts without rows, and one-row experts outside any group (decode: every expert has one row), keep the GEMV.
    /// A group has at most <see cref="CudaKernels.MoeMmqMaxExperts"/> members and at most <paramref name="rowCap"/> rows; the caller has checked that one expert fits.
    /// </summary>
    internal static int PlanMmqGroup(int[] offsets, int eBegin, ref int e, int eEnd, int rowCap, Span<int> ids, Span<bool> handled, out int firstRow, out int maxRows)
    {
        int n = 0, pendingSingles = 0;
        firstRow = 0; maxRows = 0;
        for (; e < eEnd && n < CudaKernels.MoeMmqMaxExperts; e++)
        {
            int batch = offsets[e + 1] - offsets[e];
            if (batch == 0) continue;
            if (batch < MmqMinRows && n == 0) continue;   // one-row experts outside a group stay on the GEMV (decode is unchanged)
            if (n == 0) firstRow = offsets[e];
            if (offsets[e + 1] - firstRow > rowCap)
            {
                if (n == 0) throw new InvalidOperationException($"MoE MMQ scratch holds {rowCap} rows; expert {e} has {batch} (the caller must check MmqRowsFit first).");
                break;   // e starts the next group
            }
            ids[n++] = e;
            maxRows = Math.Max(maxRows, batch);
            pendingSingles = batch < MmqMinRows ? pendingSingles + 1 : 0;
        }
        // Trailing one-row members add nothing to the launch's range and keep the GEMV: drop them from the group again.
        while (pendingSingles-- > 0) n--;
        for (int i = 0; i < n; i++) handled[ids[i] - eBegin] = true;
        // Everything between the first and last member is a member (no expert with rows is left inside the range).
        return n;
    }

    /// <summary>
    /// Runs one projection of experts <c>[eBegin, eEnd)</c> through the in-place MMQ (#2292): experts with rows are grouped (see <see cref="PlanMmqGroup"/>), each
    /// group's input rows are quantized to q8 once and one launch computes every expert of the group. Rows of expert <c>e</c> are
    /// <c>[offsets[e], offsets[e+1])</c> of <paramref name="inputF32"/> (stride <paramref name="k"/>) and of the outputs (stride <paramref name="m"/>).
    /// <paramref name="weightsB"/> runs a second projection of the same input (gate and up share it) from the same quantized rows. Experts the MMQ computed are
    /// marked in <paramref name="handled"/>.
    /// </summary>
    private static unsafe void RunMmqProjection(int eBegin, int eEnd, int[] offsets, nint inputF32, int k,
        QuantizationType qtA, ReadOnlySpan<nint> weightsA, nint outputA,
        QuantizationType qtB, ReadOnlySpan<nint> weightsB, nint outputB,
        int m, CudaMoeScratch scratch, CudaKernels kernels, nint stream, Span<bool> handled)
    {
        int rowCap = scratch.MmqRowsFor(k);
        var group = new CudaKernels.MoeMmqGroup();
        Span<int> ids = stackalloc int[CudaKernels.MoeMmqMaxExperts];
        handled.Clear();
        int e = eBegin;
        while (e < eEnd)
        {
            int n = PlanMmqGroup(offsets, eBegin, ref e, eEnd, rowCap, ids, handled, out int first, out int maxRows);
            if (n == 0) { if (e >= eEnd) break; continue; }
            for (int i = 0; i < n; i++)
            {
                group.W[i] = (ulong)weightsA[ids[i]];
                group.RowStart[i] = offsets[ids[i]];
            }
            int last = offsets[ids[n - 1] + 1];
            group.RowStart[n] = last;
            int rows = last - first;
            nint xq = scratch.MmqScratch, xmeta = scratch.MmqScratch + (nint)((long)rows * k);
            kernels.LaunchMoeMmqQuantizeRows(inputF32 + (nint)((long)first * k * sizeof(float)), xq, xmeta, k, rows, stream);
            kernels.LaunchMoeMmq(qtA, group, n, maxRows, xq, xmeta, outputA, m, k, stream);
            for (int i = 0; i < n; i++) CountProjection(qtA, ProjectionPath.InPlace);
            if (!weightsB.IsEmpty)
            {
                for (int i = 0; i < n; i++) group.W[i] = (ulong)weightsB[ids[i]];
                kernels.LaunchMoeMmq(qtB, group, n, maxRows, xq, xmeta, outputB, m, k, stream);
                for (int i = 0; i < n; i++) CountProjection(qtB, ProjectionPath.InPlace);
            }
        }
    }

    /// <summary>
    /// Projection helper that branches on <paramref name="precision"/>:
    /// <list type="bullet">
    /// <item>F32 weights → cuBLAS LinearF32 directly.</item>
    /// <item>Quantized + decode batch=1 + K%256==0 + quantized GEMV kernel
    ///     available for the dtype → convert F32 input to F16 (K elements),
    ///     <see cref="CudaKernels.LaunchQuantizedGemv"/> producing F16 output
    ///     (M elements), convert F16 output to F32. **3 launches** total per
    ///     projection, all small per-element kernels — eliminates the full
    ///     M*K dequant materialisation.</item>
    /// <item>Quantized fallback (prefill, K not aligned, or no GEMV kernel) →
    ///     <see cref="CudaKernels.LaunchDequantToF16"/> + F16→F32 convert +
    ///     LinearF32. Same 3 launches but each does M*K work.</item>
    /// </list>
    /// </summary>
    /// <remarks>
    /// V2-Lite Q4_K_M numbers: gate_proj/up_proj have K=hidden=2048 stored as Q4_K
    /// (256-aligned ✓), take the GEMV fast path. down_proj has K=intermediate=1408
    /// stored as Q8_0 (block_size=32, 32-aligned ✓) — also takes the GEMV fast
    /// path now that the gate uses per-quant-type minimum K alignment via
    /// <see cref="CudaKernels.MinKAlignmentFor(QuantizationType)"/>. All three
    /// MoE projections benefit; only the (rare) prefill batch&gt;1 case falls
    /// through to the dequant-then-GEMM fallback.
    /// </remarks>
    private static void ProjectF32OrQuant(
        MoePrecision precision, nint cublasHandle, CudaKernels kernels, nint stream,
        nint inputF32, int batch, int K, int M,
        nint weightF32, nint weightQuant, QuantizationType weightQt,
        nint dequantF16, nint dequantF32, nint outputF32,
        nint gemvInputF16, nint gemvOutputF16,
        Action<nint, nint, nint, int, int, int, nint>? packedQ4Projection = null, CudaMoeScratch? mmqScratch = null)
    {
        if (precision == MoePrecision.Quantized && weightQt == QuantizationType.Q4_0 && packedQ4Projection is not null)
        { CountProjection(weightQt, ProjectionPath.InPlace); packedQ4Projection(weightQuant, inputF32, outputF32, M, K, batch, stream); return; }
        if (precision == MoePrecision.Quantized && weightQt == QuantizationType.Q4_1 && kernels.HasQ4_1Gemm
            && (K & 31) == 0)
        {
            CountProjection(weightQt, ProjectionPath.InPlace);
            // Q4_1 (Flint, #1172): decode GEMV and multi-token GEMM both read the blocks in place on F32 activations, so
            // there is no dequant scratch (rule 2) and no F16 round trip of a large routed SwiGLU output.
            kernels.LaunchQuantizedGemmQ4_1F32(weightQuant, inputF32, outputF32, M, K, batch, stream);
            return;
        }
        if (precision == MoePrecision.Quantized)
        {
            // Fast path: direct quantized GEMV when batch=1, K satisfies the
            // per-quant-type alignment (block-32 quants need K%32==0; K-quants
            // need K%256==0), and a kernel exists for this quant type. Avoids
            // materialising the full M*K dequant scratch on every projection —
            // typically an order of magnitude smaller memory footprint per launch.
            int minKAlign = CudaKernels.MinKAlignmentFor(weightQt);
            bool gemvEligible = batch == 1
                && (K % minKAlign) == 0
                && kernels.HasQuantizedGemvKernel(weightQt);
            // #2292: a multi-row call of a type the in-place MMQ covers (the per-expert LoRA loop, a generic shared expert, a bucketed expert whose
            // layer has biases) reads the blocks in place, its rows quantized to q8 into the projection scratch, instead of widening below.
            if (batch >= MmqMinRows && mmqScratch is not null && CanMmq(precision, kernels, weightQt, M, K, mmqScratch) && mmqScratch.MmqRowsFor(K) >= batch)
            {
                CountProjection(weightQt, ProjectionPath.InPlace);
                kernels.LaunchMmqSingle(weightQt, weightQuant, inputF32, outputF32, M, K, batch, mmqScratch.MmqScratch, stream);
                return;
            }
            if (gemvEligible)
            {
                CountProjection(weightQt, ProjectionPath.Gemv);
                kernels.LaunchConvertF32ToF16(inputF32, gemvInputF16, K, stream);
                kernels.LaunchQuantizedGemv(weightQuant, weightQt,
                    gemvInputF16, gemvOutputF16, M, K, stream);
                kernels.LaunchConvertF16ToF32(gemvOutputF16, outputF32, M, stream);
                return;
            }

            // Fallback: dequant entire weight to F16 → convert to F32 → LinearF32. A rule-2 expansion (6 bytes per weight element of scratch, per call),
            // counted so a test can assert it is not taken where an in-place kernel exists (#2292).
            CountProjection(weightQt, ProjectionPath.Widen);
            kernels.LaunchDequantToF16(weightQuant, weightQt, dequantF16, M * K, stream);
            kernels.LaunchConvertF16ToF32(dequantF16, dequantF32, M * K, stream);
            CudaGemm.LinearF32(cublasHandle, inputF32, dequantF32, outputF32,
                batch, K, M, stream);
        }
        else
        {
            CudaGemm.LinearF32(cublasHandle, inputF32, weightF32, outputF32,
                batch, K, M, stream);
        }
    }

    /// <summary>
    /// Phase B: dispatch grouped quantized GEMV for the gate and up projections
    /// across all <paramref name="kActive"/> active experts in just two kernel
    /// launches (instead of <c>2 × kActive</c> per-expert launches). Caller
    /// guarantees decode batch=1 (single shared input row), <c>hidden % 256 == 0</c>,
    /// and <see cref="CudaKernels.HasMoeGroupedGemv(QuantizationType)"/> is true
    /// for both projection dtypes. After this returns, expert <c>e</c>'s gate
    /// and up F32 outputs occupy <c>scratch.GateBatch[e_local * I .. (e_local+1) * I)</c>
    /// and <c>scratch.UpBatch[e_local * I .. (e_local+1) * I)</c> where
    /// <c>e_local = expertLocalIdx[e]</c>.
    /// </summary>
    private static void DispatchGroupedGateUp(
        nint hiddenF32, CudaMoeLayerWeights weights,
        CudaMoeScratch scratch, CudaKernels kernels, nint stream,
        Span<int> expertLocalIdx, int kActive, int hidden, int I,
        ReadOnlySpan<int> downSlots = default, ReadOnlySpan<int> downOffsets = default)
    {
        int E = weights.NumExperts;
        bool withDown = !downOffsets.IsEmpty;

        // Build host-side ptr arrays (4 × kActive nints, all packed into one
        // contiguous block matching the device-side layout).
        //   slice 0: gate weights[0..kActive)
        //   slice 1: gate outputs[0..kActive)
        //   slice 2: up weights  [0..kActive)
        //   slice 3: up outputs  [0..kActive)
        //   slice 4: down weights[0..kActive)  (withDown only: the fully grouped Q4_1 body)
        //   slice 5: routing slot of each expert (withDown only; decode has one token, so offsets[e] is its entry)
        int slices = withDown ? 6 : 4;
        long* hostPtrs = stackalloc long[slices * kActive];

        // Walk experts in increasing global id (matches the per-expert loop
        // ordering), skipping inactive ones. eLocal = position in the compacted
        // [0, kActive) array. Per-expert F16 output offsets land at e_local * I
        // halfs into the staging buffers.
        int eLocal = 0;
        long iBytesF16 = (long)I * sizeof(ushort);
        for (int e = 0; e < E; e++)
        {
            if (expertLocalIdx[e] < 0) continue;
            hostPtrs[0 * kActive + eLocal] = (long)weights.GateProj[e];
            hostPtrs[1 * kActive + eLocal] = (long)(scratch.GroupedGateF16 + (nint)((long)eLocal * iBytesF16));
            hostPtrs[2 * kActive + eLocal] = (long)weights.UpProj[e];
            hostPtrs[3 * kActive + eLocal] = (long)(scratch.GroupedUpF16 + (nint)((long)eLocal * iBytesF16));
            if (withDown)
            {
                hostPtrs[4 * kActive + eLocal] = (long)weights.DownProj[e];
                hostPtrs[5 * kActive + eLocal] = downSlots[downOffsets[e]];
            }
            eLocal++;
        }

        // One synchronous HtoD copy of all 4 ptr arrays at once. Source is
        // stack-local — must complete before this method returns. Sync HtoD
        // (cuMemcpyHtoD_v2) on pageable memory is immediate.
        long ptrBytes = (long)slices * kActive * sizeof(long);
        CudaDriverApi.cuMemcpyHtoD_v2(
            scratch.GroupedPtrArrays, (nint)hostPtrs, (nuint)ptrBytes).ThrowOnError();
        LaunchGroupedGateUp(hiddenF32, weights, scratch, kernels, stream, kActive, hidden, I);
    }

    /// <summary>
    /// The launches of the grouped decode gate / up projections over the pointer arrays in
    /// <see cref="CudaMoeScratch.GroupedPtrArrays"/> (built on the host by <see cref="DispatchGroupedGateUp"/>, or on the
    /// device by <c>moe_build_grouped_ptrs</c>, #1182): F16 input, grouped GEMVs, F32 outputs in <c>GateBatch</c> /
    /// <c>UpBatch</c> as <c>[kActive, I]</c>.
    /// </summary>
    private static void LaunchGroupedGateUp(nint hiddenF32, CudaMoeLayerWeights weights, CudaMoeScratch scratch,
        CudaKernels kernels, nint stream, int kActive, int hidden, int I)
    {
        // Convert the shared input hidden vector F32→F16 once.
        kernels.LaunchConvertF32ToF16(hiddenF32, scratch.GemvInputF16, hidden, stream);

        // Slice out the device-side ptr arrays.
        long perArrayBytes = (long)kActive * sizeof(long);
        nint gateWeightsDev = scratch.GroupedPtrArrays;
        nint gateOutputsDev = scratch.GroupedPtrArrays + (nint)perArrayBytes;
        nint upWeightsDev   = scratch.GroupedPtrArrays + (nint)(2 * perArrayBytes);
        nint upOutputsDev   = scratch.GroupedPtrArrays + (nint)(3 * perArrayBytes);

        // Launch grouped gate + grouped up GEMVs. Each kernel walks (M output
        // rows) × (kActive experts) blocks.
        kernels.LaunchMoeGroupedGemv(
            gateWeightsDev, gateOutputsDev,
            scratch.GemvInputF16, weights.GateProjQuantType,
            M: I, K: hidden, kActive: kActive, stream);
        kernels.LaunchMoeGroupedGemv(
            upWeightsDev, upOutputsDev,
            scratch.GemvInputF16, weights.UpProjQuantType,
            M: I, K: hidden, kActive: kActive, stream);

        // Convert F16 outputs (kActive × I halfs each) → F32 in one launch each
        // into the existing gate/up F32 batch buffers, which the per-expert loop
        // below treats as a [kActive, I] layout and slices via e_local * I offsets.
        long elemsAll = (long)kActive * I;
        kernels.LaunchConvertF16ToF32(scratch.GroupedGateF16, scratch.GateBatch, (int)elemsAll, stream);
        kernels.LaunchConvertF16ToF32(scratch.GroupedUpF16,   scratch.UpBatch,   (int)elemsAll, stream);
    }
}

/// <summary>
/// Caller-owned per-call scratch buffers for <see cref="CudaMoeFfn.Forward"/>.
/// Sized to (<c>seqLen</c>, <c>numExperts</c>, <c>topK</c>, <c>moeIntermediateSize</c>,
/// <c>sharedIntermediateSize</c>); reallocated with power-of-2 growth on demand.
/// Reused across layers and forward calls.
/// </summary>
public sealed unsafe class CudaMoeScratch : IDisposable
{
    private nint _logits;            // [seqLen, numExperts] F32
    private nint _topkIdx;           // [seqLen, topK]       int32
    private nint _topkWeight;        // [seqLen, topK]       F32
    private nint _tokenIndices;      // [seqLen * topK]      int32 (per-expert slice)
    private nint _singleTokenScratch;// [1]                  int32 (mixed-slot fallback)
    private nint _gatheredInput;     // [seqLen * topK, hidden] F32 worst case
    private nint _gateBatch;         // [seqLen * topK, I]   F32
    private nint _upBatch;           // [seqLen * topK, I]   F32
    private nint _siluBatch;         // [seqLen * topK, I]   F32
    private nint _downBatch;         // [seqLen * topK, hidden] F32
    private nint _downRowScale;      // [seqLen * topK]      F32 (power-of-two down-input factors, #1172)
    private nint _sharedGateBatch;   // [seqLen, sI]         F32
    private nint _sharedUpBatch;
    private nint _sharedSiluBatch;
    private nint _sharedDownBatch;   // [seqLen, hidden]     F32
    private nint _sharedScale;       // [seqLen]             F32

    // Quantized-path dequant scratches: F16 for the LaunchDequantToF16 output,
    // F32 for the cuBLAS-LinearF32-consumed weight after F16→F32 conversion.
    // Sized to the largest single projection (max(I*hidden, hidden*sI) elements).
    // Reused across all per-expert and per-shared-expert calls in a forward.
    private nint _dequantF16;         // F16 scratch (sizeof(ushort) per elem); a view into _projScratch
    private nint _dequantF32;         // F32 scratch (sizeof(float) per elem); a view into _projScratch
    private nint _projScratch;        // owns the two views above, and the in-place MMQ's q8 activations (#2292)
    private long _projScratchBytes;
    private long _dequantElems;
    private bool _capQuantized;

    // Direct-quantized-GEMV path scratches (decode batch=1 with K%256==0):
    // _gemvInputF16 holds K halfs (input row converted F32→F16 once per
    // (expert, projection) — only when GEMV-eligible); _gemvOutputF16 holds
    // M halfs (LaunchQuantizedGemv output, then converted F16→F32 into the
    // existing F32 output buffer). Both small (~2-4 KB each at V2-Lite).
    private nint _gemvInputF16;       // K_max halfs
    private nint _gemvOutputF16;      // M_max halfs
    private long _gemvKMax;
    private long _gemvMMax;

    // Phase-B grouped-GEMV scratch (decode batch=1, all K_active experts in
    // one launch). Two F16 staging buffers — one per projection (gate, up) —
    // each holding K_active_max × I_max halfs. After the grouped kernel, the
    // F16 outputs are converted to F32 in one launch into the existing
    // _gateBatch / _upBatch buffers (which are already sized [K_active_max, I]).
    // Plus a small device-resident pointer-array buffer (4 × K_active_max
    // nints — gate-weights, gate-outputs, up-weights, up-outputs).
    private nint _groupedGateF16;     // [K_active_max, I_max] halfs
    private nint _groupedUpF16;       // [K_active_max, I_max] halfs
    private nint _groupedPtrArrays;   // 4 × K_active_max nints (8 bytes each)
    private nint _hostTopkIdx;        // pinned host [maxBatch] int32
    // #2342: keyed by the bank (its expert count and first pointers), not by the CudaMoeLayerWeights object: a host that builds a new view of the same bank on every call (the
    // qwen3moe-hybrid host) never hit the old reference-keyed cache and allocated one more table per layer per decoded token. The pointer lists are kept to check a hit.
    private readonly record struct ExpertTableKey(int Experts, nint Gate0, nint Up0, nint Down0);
    private sealed class ExpertTableEntry(nint table, nint[] gate, nint[] up, nint[] down)
    {
        public nint Table = table;
        public readonly nint[] Gate = gate, Up = up, Down = down;
    }
    private readonly Dictionary<ExpertTableKey, ExpertTableEntry> _expertTables = new();
    private readonly List<nint> _retiredExpertTables = new();
    private long _groupedActiveMax;   // K_active_max actually allocated for
    private long _groupedIMax;        // I_max actually allocated for

    private int _capSeqLen, _capE, _capK, _capHidden, _capI, _capSI;
    private bool _capHasShared;
    private bool _externalRows;   // #2349: the row buffers are views into memory the host owns

    /// <summary>
    /// The row-dependent routed-expert buffers, each sized as <see cref="EnsureCapacity"/> sizes it. <c>Silu</c> may be <c>Gate</c> and <c>Down</c> may be <c>Gathered</c>, at exactly the same
    /// address: every body writes the one row for row after the last read of the other.
    /// </summary>
    internal readonly record struct RowBuffers(nint Logits, nint TopkIdx, nint TopkWeight, nint TokenIndices, nint Gathered, nint Gate, nint Up, nint Silu, nint Down, nint RowScale);

    /// <summary>
    /// Runs on row buffers the host owns (#2349), so a host can place them over memory of its other stages. This object then allocates only its row-independent buffers and the
    /// pinned top-k ids, and <see cref="EnsureCapacity"/> refuses a shape beyond the one given here instead of growing. Opt-in: hosts that never call it are unchanged.
    /// </summary>
    internal void UseRowBuffers(in RowBuffers b, int rows, int numExperts, int topK, int hidden, int moeIntermediate, bool quantized)
    {
        Free();
        _externalRows = true;
        _capSeqLen = 0;
        Generation++;
        _capE = numExperts; _capK = topK; _capHidden = hidden; _capI = moeIntermediate; _capSI = 0;
        _capHasShared = false;
        AllocateRowIndependent((long)rows * topK, hasShared: false, quantized);
        _logits = b.Logits; _topkIdx = b.TopkIdx; _topkWeight = b.TopkWeight; _tokenIndices = b.TokenIndices;
        _gatheredInput = b.Gathered; _gateBatch = b.Gate; _upBatch = b.Up; _siluBatch = b.Silu; _downBatch = b.Down; _downRowScale = b.RowScale;
        _capSeqLen = rows;
    }

    /// <summary>Total allocated bytes across all scratch buffers.</summary>
    public long AllocatedBytes { get; private set; }

    /// <summary>Bumped whenever the buffers are reallocated: a captured graph that uses them is then stale.</summary>
    internal int Generation { get; private set; }

    internal nint Logits => _logits;
    internal nint TopkIdx => _topkIdx;
    internal nint TopkWeight => _topkWeight;
    internal nint TokenIndices => _tokenIndices;
    internal nint SingleTokenScratch => _singleTokenScratch;
    internal nint GatheredInput => _gatheredInput;
    internal nint GateBatch => _gateBatch;
    internal nint UpBatch => _upBatch;
    internal nint SiluBatch => _siluBatch;
    internal nint DownBatch => _downBatch;
    internal nint DownRowScale => _downRowScale;
    internal nint SharedGateBatch => _sharedGateBatch;
    internal nint SharedUpBatch => _sharedUpBatch;

    internal nint SharedSiluBatch => _sharedSiluBatch;
    internal nint SharedDownBatch => _sharedDownBatch;
    internal nint SharedScale => _sharedScale;
    internal nint DequantF16 => _dequantF16;
    internal nint DequantF32 => _dequantF32;

    /// <summary>Base of the projection scratch the in-place MMQ quantizes an expert group's activations into (#2292).</summary>
    internal nint MmqScratch => _projScratch;

    /// <summary>Rows of width <paramref name="k"/> whose q8 activations (<c>k</c> bytes + <c>k / 32</c> meta words each) fit <see cref="MmqScratch"/>.</summary>
    internal int MmqRowsFor(int k) => k <= 0 ? 0 : (int)Math.Min(int.MaxValue, _projScratchBytes / ((long)k + k / 32 * 4));
    internal nint GemvInputF16 => _gemvInputF16;
    internal nint GemvOutputF16 => _gemvOutputF16;
    internal nint GroupedGateF16 => _groupedGateF16;
    internal nint GroupedUpF16 => _groupedUpF16;
    internal nint GroupedPtrArrays => _groupedPtrArrays;

    /// <summary>
    /// The layer's routed expert pointers on the device as int64 <c>[gate E | up E | down E]</c>, uploaded on first use and
    /// kept for the scratch's lifetime (device-routed decode, #1182; 6 KiB per 256-expert layer).
    /// </summary>
    internal unsafe nint ExpertTable(CudaMoeLayerWeights weights)
    {
        int e = weights.NumExperts;
        var key = new ExpertTableKey(e, e > 0 ? weights.GateProj[0] : 0, e > 0 ? weights.UpProj[0] : 0, e > 0 ? weights.DownProj[0] : 0);
        bool known = _expertTables.TryGetValue(key, out var entry);
        if (known && entry!.Gate.AsSpan().SequenceEqual(weights.GateProj.AsSpan(0, e))
            && entry.Up.AsSpan().SequenceEqual(weights.UpProj.AsSpan(0, e)) && entry.Down.AsSpan().SequenceEqual(weights.DownProj.AsSpan(0, e)))
            return entry.Table;   // allocation-free on the decode path: one lookup and 3 x E compares
        // A bank whose first pointers match but whose others differ is another bank: a new table is built. The old one may still be read by queued work, so it is retired and freed with the scratch.
        if (known) _retiredExpertTables.Add(entry!.Table);
        var host = new long[3 * e];
        for (int i = 0; i < e; i++)
        {
            host[i] = weights.GateProj[i];
            host[e + i] = weights.UpProj[i];
            host[2 * e + i] = weights.DownProj[i];
        }
        long bytes = host.Length * sizeof(long);
        CudaDriverApi.cuMemAlloc_v2(out nint table, (nuint)bytes).ThrowOnError();
        fixed (long* p = host)
            CudaDriverApi.cuMemcpyHtoD_v2(table, (nint)p, (nuint)bytes).ThrowOnError();
        _expertTables[key] = new ExpertTableEntry(table, weights.GateProj[..e], weights.UpProj[..e], weights.DownProj[..e]);
        return table;
    }

    /// <summary>Pinned host copy of the top-k ids <c>[seqLen * topK]</c> (async read-back, #1202).</summary>
    internal nint HostTopkIdx => _hostTopkIdx;
    internal long GroupedActiveMax => _groupedActiveMax;
    internal long GroupedIMax => _groupedIMax;

    /// <summary>
    /// Device bytes of the row-dependent scratch per row of capacity (#2292): logits, top-k ids / weights / token indices, the gathered input, the gate / up / silu batches and
    /// the down batch (all F32, <c>top-k</c> assignments per row), and the shared-expert batches. One list with <see cref="EnsureCapacity"/>'s allocations, so a chunk-size
    /// estimate and the allocation cannot drift apart. Pure, so it is unit-testable without a GPU.
    /// </summary>
    internal static long PerRowBytes(int numExperts, int topK, int hidden, int moeIntermediate, int sharedIntermediate)
    {
        long perAssignment = (long)hidden * 4 * 2 + (long)moeIntermediate * 4 * 3 + 4 /*topk weight*/ + 4 /*topk idx*/ + 8 /*token indices x2*/ + 4 /*row scale*/;
        long shared = sharedIntermediate > 0 ? ((long)sharedIntermediate * 3 + hidden + 1) * 4 : 0;
        return (long)numExperts * 4 + topK * perAssignment + shared;
    }

    /// <summary>Device bytes of the row-dependent scratch at <paramref name="cap"/> rows of capacity (<see cref="PerRowBytes"/>).</summary>
    internal static long BytesAt(long cap, int numExperts, int topK, int hidden, int moeIntermediate, int sharedIntermediate)
        => cap * PerRowBytes(numExperts, topK, hidden, moeIntermediate, sharedIntermediate);

    /// <summary>Capacity <see cref="EnsureCapacity"/> allocates for <paramref name="seqLen"/> rows (the next power of two).</summary>
    internal static int CapacityFor(int seqLen) => (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(seqLen, 1));

    /// <summary>Row capacity currently allocated (0 before the first use).</summary>
    internal int CapacityRows => _capSeqLen;

    /// <summary>Ensures all scratch buffers fit the requested workload.</summary>
    public void EnsureCapacity(int seqLen, CudaMoeLayerWeights weights)
    {
        bool hasShared = weights.NumSharedExperts > 0 && weights.SharedIntermediateSize > 0;
        bool quantized = weights.Precision == MoePrecision.Quantized;
        if (Covers(seqLen, weights.NumExperts, weights.NumExpertsPerTok, weights.HiddenSize, weights.MoeIntermediateSize, hasShared ? weights.SharedIntermediateSize : 0)
            && (_capQuantized || !quantized))
            return;
        if (_externalRows)
            throw new InvalidOperationException($"MoE scratch on host-owned row buffers holds {_capSeqLen} rows of {_capE} experts (top-{_capK}); {seqLen} rows of {weights.NumExperts} (top-{weights.NumExpertsPerTok}) were not prepared.");

        // Every dimension only grows (#2292): two layer shapes that alternate (a trunk and an MTP head with another expert count) used to shrink this to the last
        // caller's shape and rows each time, so the next long forward grew it again in the middle of its layers.
        int newCap = CapacityFor(Math.Max(seqLen, _capSeqLen));
        int capE = Math.Max(weights.NumExperts, _capE), capK = Math.Max(weights.NumExpertsPerTok, _capK), capHidden = Math.Max(weights.HiddenSize, _capHidden);
        int capI = Math.Max(weights.MoeIntermediateSize, _capI), capSI = hasShared ? Math.Max(weights.SharedIntermediateSize, _capSI) : _capSI;
        hasShared |= _capHasShared;
        quantized |= _capQuantized;

        // No admission here: most hosts grow this inside their layer loop, where a refusal would come after K/V or recurrent state has moved. A host that sizes its scratch before
        // anything moves admits it there, at cuMemAlloc (CudaAdmission.GateAllocations; the qwen4exp host, #2292).
        Free();
        _capSeqLen = 0;   // set last: a refused allocation below must not leave a capacity that is not there
        Generation++;

        _capE = capE;
        _capK = capK;
        _capHidden = capHidden;
        _capI = capI;
        _capSI = capSI;
        _capHasShared = hasShared;

        long maxBatch = (long)newCap * _capK;

        _logits = AllocF32((long)newCap * _capE);
        _topkIdx = AllocInt32(maxBatch);
        _topkWeight = AllocF32(maxBatch);
        _tokenIndices = AllocInt32(2 * maxBatch);   // [row token | assignment row] for the bucketed body
        _gatheredInput = AllocF32(maxBatch * _capHidden);
        _gateBatch = AllocF32(maxBatch * _capI);
        _upBatch = AllocF32(maxBatch * _capI);
        _siluBatch = AllocF32(maxBatch * _capI);
        _downBatch = AllocF32(maxBatch * _capHidden);
        _downRowScale = AllocF32(maxBatch);

        if (hasShared)
        {
            _sharedGateBatch = AllocF32((long)newCap * _capSI);
            _sharedUpBatch = AllocF32((long)newCap * _capSI);
            _sharedSiluBatch = AllocF32((long)newCap * _capSI);
            _sharedDownBatch = AllocF32((long)newCap * _capHidden);
            _sharedScale = AllocF32(newCap);
        }
        AllocateRowIndependent(maxBatch, hasShared, quantized);
        _capSeqLen = newCap;
    }

    /// <summary>The pinned top-k ids and the buffers whose size does not depend on the row count.</summary>
    private void AllocateRowIndependent(long maxBatch, bool hasShared, bool quantized)
    {
        CudaDriverApi.cuMemHostAlloc(out _hostTopkIdx, (nuint)(maxBatch * sizeof(int)), 0).ThrowOnError();
        _singleTokenScratch = AllocInt32(1);

        // Dequant scratch — quantized path only. Sized to the largest single
        // projection across routed (I × hidden) and shared (sI × hidden).
        // Two buffers: F16 dequant target + F32 conversion target. Both
        // reused across all per-expert calls in a forward.
        bool isQuant = quantized;
        _capQuantized = isQuant;
        if (isQuant)
        {
            long routedMax = (long)_capI * _capHidden;
            long sharedMax = hasShared ? (long)_capSI * _capHidden : 0;
            long maxElems = Math.Max(routedMax, sharedMax);
            // #2292: one block serves both the widen fallback (F16 dequant, then its F32 copy) and the in-place MMQ's q8 activations of one expert group:
            // rows x (K + K/32 x 4) bytes, rows = maxBatch / capK = the row capacity, the most rows one expert (or the shared expert) can have. They are never
            // live together: every projection runs on one stream. Re-sized whenever either need grows (the row capacity grows without maxElems changing).
            long dequantBytes = maxElems * (sizeof(ushort) + sizeof(float));
            long rows = _capK > 0 ? Math.Max(1, maxBatch / _capK) : 1;
            long kMaxQ = Math.Max(_capHidden, Math.Max(_capI, _capSI));
            long projBytes = Math.Max(dequantBytes, rows * (kMaxQ + kMaxQ / 32 * 4));
            if (projBytes > _projScratchBytes)
            {
                FreeIf(ref _projScratch);
                CudaDriverApi.cuMemAlloc_v2(out _projScratch, (nuint)projBytes).ThrowOnError();
                AllocatedBytes += projBytes - _projScratchBytes;
                _projScratchBytes = projBytes;
            }
            _dequantF16 = _projScratch;
            _dequantF32 = _projScratch + (nint)(maxElems * sizeof(ushort));
            _dequantElems = maxElems;

            // Direct-quantized-GEMV path scratches. K_max = max input dim
            // across all projections (= hidden for gate/up, intermediate for
            // down). M_max = max output dim. ~4 KB each at V2-Lite scale.
            long kMax = Math.Max(_capHidden, _capI);
            long mMax = Math.Max(_capI, _capHidden);
            if (hasShared)
            {
                kMax = Math.Max(kMax, _capSI);
                mMax = Math.Max(mMax, _capSI);
            }
            if (kMax > _gemvKMax)
            {
                FreeIf(ref _gemvInputF16);
                long bytes = kMax * sizeof(ushort);
                CudaDriverApi.cuMemAlloc_v2(out _gemvInputF16, (nuint)bytes).ThrowOnError();
                AllocatedBytes += bytes;
                _gemvKMax = kMax;
            }
            if (mMax > _gemvMMax)
            {
                FreeIf(ref _gemvOutputF16);
                long bytes = mMax * sizeof(ushort);
                CudaDriverApi.cuMemAlloc_v2(out _gemvOutputF16, (nuint)bytes).ThrowOnError();
                AllocatedBytes += bytes;
                _gemvMMax = mMax;
            }

            // Phase-B grouped-GEMV scratch. K_active_max = numExpertsPerTok (decode
            // sees up to K active experts per token; we route per-token into K_active
            // slots). I_max = MoE intermediate (the per-projection output dim).
            long activeMax = _capK;
            long iMaxGrouped = _capI;
            long needGroupedF16 = activeMax * iMaxGrouped * sizeof(ushort);
            if (activeMax > _groupedActiveMax || iMaxGrouped > _groupedIMax)
            {
                FreeIf(ref _groupedGateF16);
                FreeIf(ref _groupedUpF16);
                FreeIf(ref _groupedPtrArrays);
                CudaDriverApi.cuMemAlloc_v2(out _groupedGateF16, (nuint)needGroupedF16).ThrowOnError();
                AllocatedBytes += needGroupedF16;
                CudaDriverApi.cuMemAlloc_v2(out _groupedUpF16, (nuint)needGroupedF16).ThrowOnError();
                AllocatedBytes += needGroupedF16;
                // 6 ptr arrays × K_active_max × sizeof(nint): gate W/out, up W/out, and for the fully grouped
                // Q4_1 decode body the down weights and each expert's routing slot (#1172).
                long ptrBytes = 6L * activeMax * sizeof(long);
                CudaDriverApi.cuMemAlloc_v2(out _groupedPtrArrays, (nuint)ptrBytes).ThrowOnError();
                AllocatedBytes += ptrBytes;
                _groupedActiveMax = activeMax;
                _groupedIMax = iMaxGrouped;
            }
        }
    }

    /// <summary>True when the buffers already serve <paramref name="rows"/> rows of this shape.</summary>
    internal bool Covers(int rows, int numExperts, int topK, int hidden, int moeIntermediate, int sharedIntermediate)
        => rows <= _capSeqLen && numExperts <= _capE && topK <= _capK && hidden <= _capHidden && moeIntermediate <= _capI
           && (sharedIntermediate <= 0 || (_capHasShared && sharedIntermediate <= _capSI));

    /// <summary>Frees the row-dependent buffers (#2292); the next <see cref="EnsureCapacity"/> allocates again. The stream must be idle.</summary>
    internal void ReleaseScratch()
    {
        if (_capSeqLen == 0 && AllocatedBytes == 0) return;
        Free();
        _capSeqLen = 0;
        Generation++;
    }

    private nint AllocF32(long elems)
    {
        long bytes = elems * sizeof(float);
        CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)bytes).ThrowOnError();
        AllocatedBytes += bytes;
        return p;
    }

    private nint AllocInt32(long elems)
    {
        long bytes = elems * sizeof(int);
        CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)bytes).ThrowOnError();
        AllocatedBytes += bytes;
        return p;
    }

    private void Free()
    {
        if (_externalRows)
            _logits = _topkIdx = _topkWeight = _tokenIndices = _gatheredInput = _gateBatch = _upBatch = _siluBatch = _downBatch = _downRowScale = 0;
        FreeIf(ref _logits); FreeIf(ref _topkIdx); FreeIf(ref _topkWeight);
        FreeIf(ref _tokenIndices); FreeIf(ref _singleTokenScratch);
        FreeIf(ref _gatheredInput);
        FreeIf(ref _gateBatch); FreeIf(ref _upBatch);
        FreeIf(ref _siluBatch); FreeIf(ref _downBatch); FreeIf(ref _downRowScale);
        FreeIf(ref _sharedGateBatch); FreeIf(ref _sharedUpBatch);
        FreeIf(ref _sharedSiluBatch); FreeIf(ref _sharedDownBatch);
        FreeIf(ref _sharedScale);
        FreeIf(ref _projScratch); _dequantF16 = _dequantF32 = 0; _projScratchBytes = 0;
        FreeIf(ref _gemvInputF16); FreeIf(ref _gemvOutputF16);
        FreeIf(ref _groupedGateF16); FreeIf(ref _groupedUpF16);
        FreeIf(ref _groupedPtrArrays);
        if (_hostTopkIdx != 0) { CudaDriverApi.cuMemFreeHost(_hostTopkIdx); _hostTopkIdx = 0; }
        _dequantElems = 0;
        _gemvKMax = 0; _gemvMMax = 0;
        _groupedActiveMax = 0; _groupedIMax = 0;
        AllocatedBytes = 0;
    }

    private static void FreeIf(ref nint ptr)
    {
        if (ptr != 0) { CudaDriverApi.cuMemFree_v2(ptr); ptr = 0; }
    }

    /// <summary>Frees every device buffer.</summary>
    public void Dispose()
    {
        Free();
        foreach (var t in _expertTables.Values) CudaDriverApi.cuMemFree_v2(t.Table);
        foreach (nint t in _retiredExpertTables) CudaDriverApi.cuMemFree_v2(t);
        _retiredExpertTables.Clear();
        _expertTables.Clear();
        _capSeqLen = 0;
    }
}
