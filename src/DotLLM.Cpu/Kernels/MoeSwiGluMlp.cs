using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Threading;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// Dense-routing top-k Mixture-of-Experts SwiGLU FFN kernel. Drops into the
/// per-layer MLP slot in a Mixtral-convention transformer block: for each
/// token the router picks the top-k experts (softmax over all N experts,
/// gather top-k, renormalise by sum), each selected expert runs a SwiGLU
/// MLP on the token, and the outputs are weighted-summed back.
/// </summary>
/// <remarks>
/// <para>
/// <b>Reference semantics.</b> This matches the HuggingFace Mixtral reference
/// (<c>transformers/models/mixtral/modeling_mixtral.py::MixtralSparseMoeBlock.forward</c>):
/// </para>
/// <code>
///   gate_logits = hidden @ gate.T                # [T, E]
///   routing    = softmax(gate_logits, dim=-1)    # full softmax
///   w, idx     = topk(routing, k, dim=-1)        # top-k probs+indices
///   w          = w / w.sum(-1, keepdim=True)     # renormalise (NOT softmax)
///   out        = sum_{e in idx} w[e] * expert_e(hidden)
/// </code>
/// <para>
/// <b>Tiebreaker.</b> Partial selection of the top-k uses a stable max-scan:
/// when two experts tie on probability, the <i>lower-indexed</i> expert
/// wins. This is deterministic and matches PyTorch's <c>torch.topk</c>
/// behaviour on the forward-order CPU path.
/// </para>
/// <para>
/// <b>GroupedGEMM execution.</b> The kernel buckets tokens by their assigned
/// expert, runs one batched SwiGLU GEMM per expert (gather → GEMM → SwiGLU →
/// GEMM → scatter), and finally accumulates each token's output by walking
/// its top-k slots in order. The per-(token,slot) accumulation order is
/// identical to the original scalar path, so the output is bit-identical.
/// </para>
/// <para>
/// <b>Two-phase routed path.</b> <see cref="Route"/> performs routing and
/// bucketing only — no expert GEMMs run yet. <see cref="ExecuteRoutedFromAssignments"/>
/// consumes those buckets and, for each <i>actually used</i> expert, runs a
/// quantized-direct or F32 SwiGLU GEMM. This avoids the per-forward dequant
/// of every routed expert (the dominant cost on Qwen3.6-A3B-style models
/// with 256 routed experts and top-k=8).
/// </para>
/// <para>
/// <b>Weight layout.</b> Routed expert weights are passed either as a single
/// strided base pointer + per-expert byte stride (production GGUF mmap path —
/// the format llama.cpp / GGUF uses for fused <c>ffn_*_exps</c> tensors) or as
/// a discontiguous <c>nint[]</c> of per-expert F32 row-major pointers
/// (synthetic test fixtures). The router <c>gateWeights</c> is row-major F32
/// <c>[numExperts, hiddenSize]</c>.
/// </para>
/// </remarks>
public static unsafe partial class MoeSwiGluMlp
{
    /// <summary>
    /// Executes the MoE SwiGLU FFN for a batch of <paramref name="seqLen"/>
    /// tokens. Reads <paramref name="hidden"/> [seqLen × hiddenSize], writes
    /// into <paramref name="output"/> [seqLen × hiddenSize].
    /// </summary>
    /// <param name="hidden">F32 input activations [seqLen × hiddenSize].</param>
    /// <param name="gateWeights">F32 router weight [numExperts × hiddenSize] row-major.</param>
    /// <param name="expertsW1">Per-expert gate_proj pointers — F32 [intermediateSize × hiddenSize] row-major, <paramref name="numExperts"/> entries.</param>
    /// <param name="expertsW2">Per-expert down_proj pointers — F32 [hiddenSize × intermediateSize] row-major.</param>
    /// <param name="expertsW3">Per-expert up_proj pointers — F32 [intermediateSize × hiddenSize] row-major.</param>
    /// <param name="output">F32 output activations [seqLen × hiddenSize]. Fully overwritten.</param>
    /// <param name="numExperts">Total expert count per layer (E).</param>
    /// <param name="numExpertsPerTok">Top-k: number of experts activated per token.</param>
    /// <param name="hiddenSize">Hidden / residual dimension (H).</param>
    /// <param name="intermediateSize">Per-expert MLP intermediate dimension (I).</param>
    /// <param name="seqLen">Number of tokens in this batch (T).</param>
    /// <param name="loraAdapter">Optional active LoRA adapter for per-expert projection deltas.</param>
    /// <param name="loraLayer">Layer index used to resolve adapter weights.</param>
    /// <param name="useGeGLU">
    /// When <c>true</c>, each expert applies the GeGLU (tanh-approximate GELU)
    /// gate activation via <see cref="FusedOps.GeGLUTanh"/> instead of SwiGLU
    /// (SiLU). Gemma 4 MoE experts use GeGLU; Mixtral / Qwen-MoE / DeepSeek use
    /// SwiGLU (the default). Shape-identical — only the gate non-linearity differs.
    /// </param>
    /// <param name="routerLora">Opt in to router LoRA (#2143): <c>mlp.gate</c> of <paramref name="loraLayer"/> joins the raw router logits before the bias, softmax and top-k, so it can change the selected experts.</param>
    [SkipLocalsInit]
    public static void Execute(
        ReadOnlySpan<float> hidden,
        ReadOnlySpan<float> gateWeights,
        ReadOnlySpan<nint> expertsW1,
        ReadOnlySpan<nint> expertsW2,
        ReadOnlySpan<nint> expertsW3,
        Span<float> output,
        int numExperts,
        int numExpertsPerTok,
        int hiddenSize,
        int intermediateSize,
        int seqLen,
        ILoraAdapter? loraAdapter = null,
        int loraLayer = -1,
        bool useGeGLU = false,
        bool routerLora = false)
    {
        // Default overload keeps the Mixtral contract: always renormalise top-k,
        // no shared expert. Qwen-MoE / DeepSeek callers go through
        // ExecuteWithSharedExpert.
        ExecuteCoreGrouped(
            hidden, gateWeights, expertsW1, expertsW2, expertsW3, output,
            numExperts, numExpertsPerTok, hiddenSize, intermediateSize, seqLen,
            normTopKProb: true,
            sharedGateProj: ReadOnlySpan<nint>.Empty,
            sharedUpProj: ReadOnlySpan<nint>.Empty,
            sharedDownProj: ReadOnlySpan<nint>.Empty,
            sharedIntermediateSize: 0, sharedExpertGate: default,
            loraAdapter, loraLayer, useGeGLU, routerLora, sharedLora: false);
    }

    /// <summary>
    /// Qwen-MoE / DeepSeek overload: computes routed top-k output + summed
    /// dense shared-expert output (optionally sigmoid-gated). Supports
    /// multiple shared experts (DeepSeek-V2/V3 <c>n_shared_experts &gt;= 1</c>):
    /// each runs a dense SwiGLU on the token and their outputs are summed
    /// before the (optional) per-token sigmoid scale is applied. Pass three
    /// empty pointer spans with <paramref name="sharedIntermediateSize"/> = 0
    /// to fall back to the pure routed path (equivalent to <see cref="Execute"/>).
    /// </summary>
    /// <param name="hidden">F32 input activations [seqLen × hiddenSize].</param>
    /// <param name="gateWeights">F32 router weight [numExperts × hiddenSize] row-major.</param>
    /// <param name="expertsW1">Per-expert gate_proj pointers — F32 [intermediateSize × hiddenSize] row-major.</param>
    /// <param name="expertsW2">Per-expert down_proj pointers — F32 [hiddenSize × intermediateSize] row-major.</param>
    /// <param name="expertsW3">Per-expert up_proj pointers — F32 [intermediateSize × hiddenSize] row-major.</param>
    /// <param name="output">F32 output activations [seqLen × hiddenSize]. Fully overwritten.</param>
    /// <param name="numExperts">Total expert count per layer (E).</param>
    /// <param name="numExpertsPerTok">Top-k: number of routed experts activated per token.</param>
    /// <param name="hiddenSize">Hidden / residual dimension (H).</param>
    /// <param name="intermediateSize">Per-routed-expert MLP intermediate dimension (I).</param>
    /// <param name="seqLen">Number of tokens in this batch (T).</param>
    /// <param name="normTopKProb">
    /// <c>true</c> → renormalise the selected top-k probabilities to sum to 1.0
    /// (Mixtral + Qwen3-MoE). <c>false</c> → use raw softmax values as gating
    /// weights (Qwen1.5-MoE default).
    /// </param>
    /// <param name="sharedGateProj">
    /// Per-shared-expert gate_proj pointers — F32 [sharedIntermediateSize × hiddenSize]
    /// row-major. Length = number of shared experts (1 for Qwen1.5-MoE; 1..N
    /// for DeepSeek-V2/V3). Empty span ⇒ no shared expert.
    /// </param>
    /// <param name="sharedUpProj">Per-shared-expert up_proj pointers, same length as <paramref name="sharedGateProj"/>.</param>
    /// <param name="sharedDownProj">Per-shared-expert down_proj pointers, same length as <paramref name="sharedGateProj"/>.</param>
    /// <param name="sharedIntermediateSize">Per-shared-expert intermediate width (0 to disable).</param>
    /// <param name="sharedExpertGate">
    /// Optional F32 [hiddenSize] sigmoid-gate weight. Length 0 → no sigmoid
    /// scaling (DeepSeek; Qwen-MoE variants without <c>shared_expert_gate</c>).
    /// </param>
    /// <param name="loraAdapter">Optional active LoRA adapter for routed per-expert projection deltas.</param>
    /// <param name="loraLayer">Layer index used to resolve adapter weights.</param>
    /// <param name="useGeGLU">
    /// When <c>true</c>, routed AND shared experts apply GeGLU
    /// (<see cref="FusedOps.GeGLUTanh"/>) instead of SwiGLU. See the
    /// <see cref="Execute(ReadOnlySpan{float}, ReadOnlySpan{float}, ReadOnlySpan{nint}, ReadOnlySpan{nint}, ReadOnlySpan{nint}, Span{float}, int, int, int, int, int, ILoraAdapter, int, bool, bool)"/>
    /// overload's remarks. Gemma 4 sets this true; all current shared-expert
    /// architectures (Qwen-MoE / DeepSeek) leave it false.
    /// </param>
    /// <param name="routerLora">Opt in to router LoRA (#2143): <c>mlp.gate</c> of <paramref name="loraLayer"/> joins the raw router logits before the bias, softmax and top-k, so it can change the selected experts.</param>
    /// <param name="sharedLora">Opt in to shared-expert LoRA (#2143): <c>mlp.shared_expert.{gate,up,down}_proj</c> and <c>mlp.shared_expert_gate</c> (before the sigmoid). Requires exactly one shared expert.</param>
    [SkipLocalsInit]
    public static void ExecuteWithSharedExpert(
        ReadOnlySpan<float> hidden,
        ReadOnlySpan<float> gateWeights,
        ReadOnlySpan<nint> expertsW1,
        ReadOnlySpan<nint> expertsW2,
        ReadOnlySpan<nint> expertsW3,
        Span<float> output,
        int numExperts,
        int numExpertsPerTok,
        int hiddenSize,
        int intermediateSize,
        int seqLen,
        bool normTopKProb,
        ReadOnlySpan<nint> sharedGateProj,
        ReadOnlySpan<nint> sharedUpProj,
        ReadOnlySpan<nint> sharedDownProj,
        int sharedIntermediateSize,
        ReadOnlySpan<float> sharedExpertGate,
        ILoraAdapter? loraAdapter = null,
        int loraLayer = -1,
        bool useGeGLU = false,
        bool routerLora = false,
        bool sharedLora = false)
    {
        ExecuteCoreGrouped(
            hidden, gateWeights, expertsW1, expertsW2, expertsW3, output,
            numExperts, numExpertsPerTok, hiddenSize, intermediateSize, seqLen,
            normTopKProb,
            sharedGateProj, sharedUpProj, sharedDownProj,
            sharedIntermediateSize, sharedExpertGate,
            loraAdapter, loraLayer, useGeGLU, routerLora, sharedLora);
    }

    /// <summary>
    /// Phase 1 of grouped MoE: routing + bucketing only. Computes top-k expert IDs per token,
    /// renormalises probabilities (when <paramref name="normTopKProb"/> is set), builds the
    /// per-expert occupancy histogram and (token, slot) bucket lists. No GEMMs run yet.
    /// Subsequent call sites use the returned assignments to dequant or directly-matmul only
    /// the touched experts.
    /// </summary>
    /// <param name="hidden">F32 input activations [seqLen × hiddenSize].</param>
    /// <param name="gateWeights">F32 router weight [numExperts × hiddenSize] row-major.</param>
    /// <param name="assignExpert">OUT: per-(token,slot) expert id [seqLen × numExpertsPerTok].</param>
    /// <param name="assignWeight">OUT: per-(token,slot) probability [seqLen × numExpertsPerTok].</param>
    /// <param name="bucketCursors">
    /// OUT: exclusive-scan offsets [numExperts+1] into <paramref name="bucketTokens"/> /
    /// <paramref name="bucketSlots"/>. Expert e's bucket lives in indices
    /// [bucketCursors[e], bucketCursors[e+1]).
    /// </param>
    /// <param name="bucketTokens">OUT: per-bucket-entry token index [seqLen × numExpertsPerTok].</param>
    /// <param name="bucketSlots">OUT: per-bucket-entry top-k slot index [seqLen × numExpertsPerTok].</param>
    /// <param name="uniqueExperts">
    /// OUT: list of distinct expert ids that received at least one token, in ascending order
    /// [≤ seqLen × numExpertsPerTok]. Caller-provided buffer; only the leading prefix is
    /// written. Use the returned count to bound iteration.
    /// </param>
    /// <param name="numExperts">Total expert count per layer (E).</param>
    /// <param name="numExpertsPerTok">Top-k: number of experts activated per token.</param>
    /// <param name="hiddenSize">Hidden / residual dimension (H).</param>
    /// <param name="seqLen">Number of tokens in this batch (T).</param>
    /// <param name="normTopKProb">When true, renormalise the selected top-k probabilities to sum to 1.0.</param>
    /// <param name="gateBias">
    /// Optional additive router bias [numExperts] applied to the gate logits before softmax/top-k
    /// (identity-MoTE / Qwen3 aux-loss-free routing). Empty span ⇒ no bias. Shifts the top-k
    /// selection; cannot be folded into <paramref name="gateWeights"/>.
    /// </param>
    /// <param name="sigmoidGating">When true, router scores are <c>sigmoid(logit)</c> instead of softmax (DeepSeek-V3 / GLM-4.7-Flash).</param>
    /// <param name="selectionBias">Optional per-expert bias added to the sigmoid scores for top-k SELECTION only (<c>exp_probs_b</c>); gating weights stay unbiased.</param>
    /// <param name="weightsScale">Multiplier applied to the final (optionally renormalised) top-k weights (<c>expert_weights_scale</c>).</param>
    /// <param name="pool">Optional pool for the router logits (split over experts, same per-row dot, so bit-identical to serial).</param>
    /// <param name="blockCoresetTopP">
    /// Clover's block expert coreset (#1828): when in (0, 1], the router logits of all <paramref name="seqLen"/> rows are restricted to
    /// one shared expert subset before softmax/top-k (<see cref="ApplyBlockCoreset"/>). 0 (the default) = off; every causal caller passes
    /// nothing, so its routing is unchanged.
    /// </param>
    /// <param name="gateWeightsBf16">
    /// Optional router weight <c>[numExperts × hiddenSize]</c> stored as BF16, read in place by <see cref="MatMul.GemmBf16(nint, float*, float*, int, int, int, ComputeThreadPool?)"/>
    /// (no F32 copy of the router is made). When non-zero it replaces <paramref name="gateWeights"/>, which may then be empty; everything after the
    /// logits (softmax, top-k, buckets) is shared with the F32 path. 0 (the default) = use <paramref name="gateWeights"/>.
    /// </param>
    /// <param name="gateWeightsQ8">
    /// Optional Q8_0 router (<see cref="MoeRouterNarrowing.GetQ8"/>), read in place by <c>MatMul.GemmQ8_0</c> (#2239). When non-zero it replaces <paramref name="gateWeights"/>
    /// (which may then be empty). 0 = F32 router.
    /// </param>
    /// <param name="loraAdapter">Optional active LoRA adapter; with <paramref name="routerLora"/> its <c>mlp.gate</c> entry of <paramref name="loraLayer"/> is added to the router logits (#2131).</param>
    /// <param name="loraLayer">Layer index used to resolve the router adapter entry.</param>
    /// <param name="routerLora">Opt in to router LoRA: the delta joins the raw logits before the router bias, softmax and top-k (llama.cpp <c>build_lora_mm</c> on <c>gate_inp</c>), so it can change the selected experts. Off by default: only hosts that validate the site opt in.</param>
    /// <returns>Number of unique experts actually used (the valid prefix length of <paramref name="uniqueExperts"/>).</returns>
    public static int Route(
        ReadOnlySpan<float> hidden,
        ReadOnlySpan<float> gateWeights,
        Span<int> assignExpert,
        Span<float> assignWeight,
        Span<int> bucketCursors,
        Span<int> bucketTokens,
        Span<int> bucketSlots,
        Span<int> uniqueExperts,
        int numExperts, int numExpertsPerTok,
        int hiddenSize, int seqLen,
        bool normTopKProb,
        ReadOnlySpan<float> gateBias = default,
        bool sigmoidGating = false,
        ReadOnlySpan<float> selectionBias = default,
        float weightsScale = 1.0f,
        ComputeThreadPool? pool = null,
        float blockCoresetTopP = 0f,
        nint gateWeightsBf16 = 0,
        ILoraAdapter? loraAdapter = null, int loraLayer = -1, bool routerLora = false,
        nint gateWeightsQ8 = 0)
    {
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        if (gateWeightsBf16 == 0 && gateWeightsQ8 == 0 && gateWeights.Length < (long)numExperts * hiddenSize)
            throw new ArgumentException("gateWeights too small", nameof(gateWeights));
        if (numExpertsPerTok <= 0 || numExpertsPerTok > numExperts)
            throw new ArgumentOutOfRangeException(nameof(numExpertsPerTok));
        if (!gateBias.IsEmpty && gateBias.Length < numExperts)
            throw new ArgumentException("gateBias too small", nameof(gateBias));

        int totalAssignments = seqLen * numExpertsPerTok;
        if (assignExpert.Length < totalAssignments) throw new ArgumentException("assignExpert too small", nameof(assignExpert));
        if (assignWeight.Length < totalAssignments) throw new ArgumentException("assignWeight too small", nameof(assignWeight));
        if (bucketCursors.Length < numExperts + 1) throw new ArgumentException("bucketCursors too small", nameof(bucketCursors));
        if (bucketTokens.Length < totalAssignments) throw new ArgumentException("bucketTokens too small", nameof(bucketTokens));
        if (bucketSlots.Length < totalAssignments) throw new ArgumentException("bucketSlots too small", nameof(bucketSlots));

        // Rent gate-logit / softmax scratch — small, per-call, allocation-free via ArrayPool.
        float[] gateLogitsBuf = ArrayPool<float>.Shared.Rent(seqLen * numExperts);
        float[] routingBuf = ArrayPool<float>.Shared.Rent(seqLen * numExperts);

        try
        {
            bucketCursors.Slice(0, numExperts + 1).Clear();

            Span<int> topkIdx = stackalloc int[numExpertsPerTok];
            Span<float> topkProb = stackalloc float[numExpertsPerTok];

            // ── 1) Gate-logit GEMV per token ──────────────────────────────────
            // Keep per-token GEMV (not batched) to preserve scalar reduction order
            // of the historical kernel — softmax/top-k decisions then bit-match.
            RouterFormatTap?.Invoke(gateWeightsQ8 != 0 ? QuantizationType.Q8_0 : gateWeightsBf16 != 0 ? QuantizationType.BF16 : QuantizationType.F32);
            fixed (float* hiddenPtr = hidden)
            fixed (float* gateWPtr = gateWeights)
            fixed (float* logitsAllPtr = gateLogitsBuf)
            {
                if (gateWeightsQ8 != 0)
                {
                    // #2239: Q8_0 router read in place (MoeRouterNarrowing); F32 activations x int8 weights widened in registers, F32 accumulate. C[t][e] layout as above.
                    MoeRouterNarrowing.GemmF32Act(gateWeightsQ8, hiddenPtr, logitsAllPtr, numExperts, hiddenSize, seqLen, pool);
                }
                else if (gateWeightsBf16 != 0)
                {
                    // BF16 router read in place; C[t][e] = hidden[t] . gate[e], the same [token][expert] layout as the F32 branches.
                    MatMul.GemmBf16(gateWeightsBf16, hiddenPtr, logitsAllPtr, numExperts, hiddenSize, seqLen, pool);
                }
                else if (pool is not null && numExperts >= 64)
                {
                    // #1159: the same per-(row, token) dot, split over expert rows; each worker reuses its rows across every
                    // token from cache instead of streaming the whole router once per token on one thread.
                    var ctx = new RouterLogitsCtx
                    {
                        Gate = gateWPtr, Hidden = hiddenPtr, Logits = logitsAllPtr,
                        NumExperts = numExperts, HiddenSize = hiddenSize, SeqLen = seqLen,
                    };
                    pool.Dispatch((nint)(&ctx), &RouterLogitsWorker);
                }
                else
                {
                    for (int t = 0; t < seqLen; t++)
                    {
                        float* x = hiddenPtr + t * hiddenSize;
                        float* logits = logitsAllPtr + t * numExperts;
                        MatMul.GemvF32(gateWPtr, x, logits, numExperts, hiddenSize);
                    }
                }
                RouterLogitsTap?.Invoke(new ReadOnlySpan<float>(hiddenPtr, seqLen * hiddenSize), new ReadOnlySpan<float>(logitsAllPtr, seqLen * numExperts), seqLen, numExperts);
            }

            // ── 1a) Router LoRA (#2131): llama.cpp build_moe_ffn computes gate_inp with build_lora_mm, so the delta joins the raw logits BEFORE the router bias, the coreset, softmax and top-k
            //        (an adapter can therefore change which experts are selected). Opt-in per host (routerLora), like sharedLora.
            if (routerLora && loraAdapter is not null)
                fixed (float* hiddenPtr = hidden)
                fixed (float* logitsAllPtr = gateLogitsBuf)
                    ApplyLoraDelta(loraAdapter, loraLayer, RouterSite, hiddenPtr, logitsAllPtr, seqLen, hiddenSize, numExperts);

            // ── 1b) Clover block expert coreset (preview forwards only, #1828) ──
            if (blockCoresetTopP > 0f)
                ApplyBlockCoreset(gateLogitsBuf.AsSpan(0, seqLen * numExperts), seqLen, numExperts, numExpertsPerTok, blockCoresetTopP);

            // ── 2) Per-token softmax + top-k + (optional) renormalise ─────────
            for (int t = 0; t < seqLen; t++)
            {
                var logitsSpan = gateLogitsBuf.AsSpan(t * numExperts, numExperts);
                var routingSpan = routingBuf.AsSpan(t * numExperts, numExperts);

                // Additive router bias (identity-MoTE / Qwen3 aux-free routing). Applied to
                // the logits before softmax/top-k so it shifts the top-k SELECTION. With
                // top-1 + normTopKProb the selected gate weight is renormalised to 1.0, so
                // the bias only moves the argmax — it cannot be folded into gateWeights.
                if (!gateBias.IsEmpty)
                {
                    for (int e = 0; e < numExperts; e++)
                        logitsSpan[e] += gateBias[e];
                }

                MoeRoutingProbe.LogitsSink?.Record(MoeRoutingProbe.Layer, t, numExpertsPerTok, logitsSpan);   // test tap: the logits the selection is made on

                if (sigmoidGating)
                {
                    // DeepSeek-V3 / GLM-4.7-Flash routing (llama.cpp build_moe_ffn, SIGMOID):
                    // probs = sigmoid(logits); top-k is chosen on probs + selection_bias, but the
                    // gating weights are the UNBIASED probs of the chosen experts. Renormalise
                    // (expert_weights_norm, sum clamped at 6.1035e-5) then scale.
                    for (int e = 0; e < numExperts; e++)
                        routingSpan[e] = 1.0f / (1.0f + PortableMath.Exp(-logitsSpan[e]));
                    if (selectionBias.IsEmpty)
                    {
                        SelectTopK(routingSpan, topkIdx, topkProb);
                    }
                    else
                    {
                        float[] scoreBuf = ArrayPool<float>.Shared.Rent(numExperts);
                        try
                        {
                            for (int e = 0; e < numExperts; e++)
                                scoreBuf[e] = routingSpan[e] + selectionBias[e];
                            SelectTopK(scoreBuf.AsSpan(0, numExperts), topkIdx, topkProb);
                        }
                        finally { ArrayPool<float>.Shared.Return(scoreBuf); }
                        for (int i = 0; i < numExpertsPerTok; i++) topkProb[i] = routingSpan[topkIdx[i]];
                    }
                }
                else
                {
                    Softmax.Execute(logitsSpan, routingSpan);
                    SelectTopK(routingSpan, topkIdx, topkProb);
                }

                if (normTopKProb)
                {
                    float sum = 0f;
                    for (int i = 0; i < numExpertsPerTok; i++) sum += topkProb[i];
                    if (sigmoidGating) sum = MathF.Max(sum, 6.103515625e-5f);
                    float invSum = sum > 0f ? 1.0f / sum : 0f;
                    for (int i = 0; i < numExpertsPerTok; i++) topkProb[i] *= invSum;
                }
                if (weightsScale != 1.0f)
                    for (int i = 0; i < numExpertsPerTok; i++) topkProb[i] *= weightsScale;

                for (int slot = 0; slot < numExpertsPerTok; slot++)
                {
                    int e = topkIdx[slot];
                    int assignIdx = t * numExpertsPerTok + slot;
                    assignExpert[assignIdx] = e;
                    assignWeight[assignIdx] = topkProb[slot];
                    bucketCursors[e]++; // histogram pass
                }
            }

            // Routing tap (#1706): off = one static read + null check per layer call.
            var routingSink = MoeRoutingProbe.Sink;
            if (routingSink is not null)
                routingSink.Record(MoeRoutingProbe.Layer, seqLen, numExpertsPerTok,
                    assignExpert.Slice(0, totalAssignments), assignWeight.Slice(0, totalAssignments));

            // ── 3) Exclusive prefix sum → bucket offsets ──────────────────────
            int running = 0;
            for (int e = 0; e <= numExperts; e++)
            {
                int c = bucketCursors[e];
                bucketCursors[e] = running;
                running += c;
            }

            // ── 4) Fill buckets with (token, slot) using per-expert write cursors ──
            int[]? cursorRented = null;
            Span<int> cursor = numExperts <= 256
                ? stackalloc int[numExperts]
                : (cursorRented = ArrayPool<int>.Shared.Rent(numExperts)).AsSpan(0, numExperts);
            for (int e = 0; e < numExperts; e++) cursor[e] = bucketCursors[e];

            try
            {
                for (int t = 0; t < seqLen; t++)
                {
                    for (int slot = 0; slot < numExpertsPerTok; slot++)
                    {
                        int assignIdx = t * numExpertsPerTok + slot;
                        int e = assignExpert[assignIdx];
                        int pos = cursor[e]++;
                        bucketTokens[pos] = t;
                        bucketSlots[pos] = slot;
                    }
                }
            }
            finally
            {
                if (cursorRented is not null) ArrayPool<int>.Shared.Return(cursorRented);
            }

            // ── 5) Materialise the ordered unique-expert list ─────────────────
            // Walk the histogram once; ascending order matches the existing
            // per-expert iteration order so accumulation stays bit-identical.
            int uniqueCount = 0;
            for (int e = 0; e < numExperts; e++)
            {
                int start = bucketCursors[e];
                int end = bucketCursors[e + 1];
                if (end - start > 0)
                {
                    if (uniqueCount < uniqueExperts.Length)
                        uniqueExperts[uniqueCount] = e;
                    uniqueCount++;
                }
            }
            return uniqueCount;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(gateLogitsBuf);
            ArrayPool<float>.Shared.Return(routingBuf);
        }
    }

    /// <summary>
    /// Phase 2 of grouped MoE: per-expert SwiGLU on the buckets produced by <see cref="Route"/>.
    /// Supports quantized weight inputs natively — when <paramref name="gateExpsQt"/> /
    /// <paramref name="upExpsQt"/> / <paramref name="downExpsQt"/> are quant types, calls the
    /// matching <c>MatMul.GemmQX</c> kernel against the raw GGUF-fused-expert tensor
    /// (base pointer + per-expert byte stride). When the quant type is F32 and a per-expert
    /// F32 pointer array is supplied (<paramref name="gateExpsF32Ptrs"/> et al.), uses those
    /// discontiguous pointers and the standard <see cref="MatMul.GemmF32(float*, float*, float*, int, int, int)"/>
    /// path — this is the synthetic-weights test fixture path.
    /// </summary>
    /// <remarks>
    /// Per-expert GEMMs scatter into disjoint <c>(token, slot)</c> rows of an internal
    /// scratch table; the final accumulation in <see cref="FinalAccumulate"/> walks
    /// <c>(t, slot=0..k-1)</c> in fixed order, preserving bit-identity with the historical
    /// kernel. When <paramref name="threadPool"/> is non-null, the outer per-expert loop is
    /// parallelised — inner GEMMs run single-threaded to avoid oversubscription.
    /// </remarks>
    /// <param name="hidden">F32 input activations [seqLen × hiddenSize].</param>
    /// <param name="gateExpsRawBase">Base pointer of the fused gate_exps tensor (M*K elements per expert).</param>
    /// <param name="gateExpsQt">Storage type of <paramref name="gateExpsRawBase"/>.</param>
    /// <param name="gateExpsRowBytes">Byte stride between consecutive experts in <paramref name="gateExpsRawBase"/>.</param>
    /// <param name="gateExpsF32Ptrs">
    /// Optional per-expert F32 pointer array; consulted only when <paramref name="gateExpsQt"/> is F32.
    /// Empty → use <paramref name="gateExpsRawBase"/> + stride.
    /// </param>
    /// <param name="upExpsRawBase">Base pointer of the fused up_exps tensor.</param>
    /// <param name="upExpsQt">Storage type of <paramref name="upExpsRawBase"/>.</param>
    /// <param name="upExpsRowBytes">Byte stride between consecutive experts in <paramref name="upExpsRawBase"/>.</param>
    /// <param name="upExpsF32Ptrs">Optional per-expert F32 pointer array; see <paramref name="gateExpsF32Ptrs"/>.</param>
    /// <param name="downExpsRawBase">Base pointer of the fused down_exps tensor.</param>
    /// <param name="downExpsQt">Storage type of <paramref name="downExpsRawBase"/>.</param>
    /// <param name="downExpsRowBytes">Byte stride between consecutive experts in <paramref name="downExpsRawBase"/>.</param>
    /// <param name="downExpsF32Ptrs">Optional per-expert F32 pointer array; see <paramref name="gateExpsF32Ptrs"/>.</param>
    /// <param name="assignExpert">Routing output: per-(token,slot) expert id.</param>
    /// <param name="assignWeight">Routing output: per-(token,slot) probability.</param>
    /// <param name="bucketCursors">Routing output: per-expert exclusive-scan offsets [numExperts+1].</param>
    /// <param name="bucketTokens">Routing output: per-bucket-entry token index.</param>
    /// <param name="bucketSlots">Routing output: per-bucket-entry top-k slot index.</param>
    /// <param name="uniqueExperts">Routing output: ordered list of touched expert ids.</param>
    /// <param name="uniqueExpertCount">Valid prefix length of <paramref name="uniqueExperts"/>.</param>
    /// <param name="output">F32 output activations [seqLen × hiddenSize]. Fully overwritten.</param>
    /// <param name="numExperts">Total expert count per layer (E).</param>
    /// <param name="numExpertsPerTok">Top-k: number of experts activated per token.</param>
    /// <param name="hiddenSize">Hidden / residual dimension (H).</param>
    /// <param name="intermediateSize">Per-expert MLP intermediate dimension (I).</param>
    /// <param name="seqLen">Number of tokens in this batch (T).</param>
    /// <param name="sharedGateProj">Per-shared-expert gate_proj F32 pointers. An entry may be 0 when <paramref name="sharedGateRaw"/> supplies the quantised weights instead.</param>
    /// <param name="sharedUpProj">Per-shared-expert up_proj pointers.</param>
    /// <param name="sharedDownProj">Per-shared-expert down_proj pointers.</param>
    /// <param name="sharedIntermediateSize">Per-shared-expert intermediate width (0 to disable).</param>
    /// <param name="sharedExpertGate">Optional F32 [hiddenSize] sigmoid-gate weight.</param>
    /// <param name="loraAdapter">Optional active LoRA adapter for routed per-expert projection deltas.</param>
    /// <param name="loraLayer">Layer index used to resolve adapter weights.</param>
    /// <param name="threadPool">Optional thread pool — when non-null the outer per-expert loop is parallelised.</param>
    /// <param name="useGeGLU">When <c>true</c>, experts apply GeGLU (tanh-approx GELU) instead of SwiGLU. Gemma 4 MoE.</param>
    /// <param name="packedLegacyExperts">When <c>true</c>, Q4_0/Q4_1/Q5_1/IQ4_NL expert banks use the packed x Q8_1 dot instead of the dequantise-to-F32 fallback (batch-invariant: per-column activation quantisation). Opt-in per model (LFM2-MoE, #1015).</param>
    /// <param name="sharedGateRaw">Optional per-shared-expert gate_proj pointers into the raw GGUF quant view, used where the matching <paramref name="sharedGateProj"/> entry is 0 (no F32 copy; #1158).</param>
    /// <param name="sharedGateRawQt">Storage type of <paramref name="sharedGateRaw"/>.</param>
    /// <param name="sharedUpRaw">Raw up_proj pointers; see <paramref name="sharedGateRaw"/>.</param>
    /// <param name="sharedUpRawQt">Storage type of <paramref name="sharedUpRaw"/>.</param>
    /// <param name="sharedDownRaw">Raw down_proj pointers; see <paramref name="sharedGateRaw"/>.</param>
    /// <param name="sharedDownRawQt">Storage type of <paramref name="sharedDownRaw"/>.</param>
    /// <param name="gateExpsScale">Optional per-expert output scale of the gate bank (<c>ffn_gate_exps.scale</c>, NVFP4 second-level
    /// scale; llama.cpp <c>build_lora_mm_id</c> multiplies the expert matmul result by <c>scale[expert]</c>). Null = none.</param>
    /// <param name="upExpsScale">Per-expert output scale of the up bank; see <paramref name="gateExpsScale"/>.</param>
    /// <param name="downExpsScale">Per-expert output scale of the down bank; see <paramref name="gateExpsScale"/>.</param>
    /// <param name="sharedGateScale">Per-tensor output scale of the shared-expert gate projection (1 = none).</param>
    /// <param name="sharedUpScale">Per-tensor output scale of the shared-expert up projection (1 = none).</param>
    /// <param name="sharedDownScale">Per-tensor output scale of the shared-expert down projection (1 = none).</param>
    /// <param name="sharedLora">When true and <paramref name="loraAdapter"/> targets <c>mlp.shared_expert.{gate,up,down}_proj</c> of <paramref name="loraLayer"/>, the delta is added to the single shared expert's projections after their output scale (#2121). Off by default: only hosts that validate those sites opt in.</param>
    [SkipLocalsInit]
    public static void ExecuteRoutedFromAssignments(
        ReadOnlySpan<float> hidden,
        nint gateExpsRawBase, QuantizationType gateExpsQt, long gateExpsRowBytes, ReadOnlySpan<nint> gateExpsF32Ptrs,
        nint upExpsRawBase, QuantizationType upExpsQt, long upExpsRowBytes, ReadOnlySpan<nint> upExpsF32Ptrs,
        nint downExpsRawBase, QuantizationType downExpsQt, long downExpsRowBytes, ReadOnlySpan<nint> downExpsF32Ptrs,
        ReadOnlySpan<int> assignExpert, ReadOnlySpan<float> assignWeight,
        ReadOnlySpan<int> bucketCursors, ReadOnlySpan<int> bucketTokens, ReadOnlySpan<int> bucketSlots,
        ReadOnlySpan<int> uniqueExperts, int uniqueExpertCount,
        Span<float> output,
        int numExperts, int numExpertsPerTok, int hiddenSize, int intermediateSize, int seqLen,
        ReadOnlySpan<nint> sharedGateProj, ReadOnlySpan<nint> sharedUpProj, ReadOnlySpan<nint> sharedDownProj,
        int sharedIntermediateSize, ReadOnlySpan<float> sharedExpertGate,
        ILoraAdapter? loraAdapter, int loraLayer,
        ComputeThreadPool? threadPool = null,
        bool useGeGLU = false,
        bool packedLegacyExperts = false,
        ReadOnlySpan<nint> sharedGateRaw = default, QuantizationType sharedGateRawQt = QuantizationType.F32,
        ReadOnlySpan<nint> sharedUpRaw = default, QuantizationType sharedUpRawQt = QuantizationType.F32,
        ReadOnlySpan<nint> sharedDownRaw = default, QuantizationType sharedDownRawQt = QuantizationType.F32,
        float[]? gateExpsScale = null, float[]? upExpsScale = null, float[]? downExpsScale = null,
        float sharedGateScale = 1f, float sharedUpScale = 1f, float sharedDownScale = 1f,
        bool sharedLora = false)
    {
        if (hidden.Length < (long)seqLen * hiddenSize)
            throw new ArgumentException("hidden too small", nameof(hidden));
        if (output.Length < (long)seqLen * hiddenSize)
            throw new ArgumentException("output too small", nameof(output));
        if ((gateExpsScale is not null && gateExpsScale.Length < numExperts)
            || (upExpsScale is not null && upExpsScale.Length < numExperts)
            || (downExpsScale is not null && downExpsScale.Length < numExperts))
            throw new ArgumentException("Per-expert scale arrays need numExperts entries.");
        if (sharedGateProj.Length != sharedUpProj.Length || sharedGateProj.Length != sharedDownProj.Length)
            throw new ArgumentException("Shared-expert weight spans must all have the same length.");

        if (seqLen == 0) return;

        int numSharedExperts = sharedGateProj.Length;
        bool hasSharedExpert = sharedIntermediateSize > 0 && numSharedExperts > 0;
        bool hasSharedGate = hasSharedExpert && sharedExpertGate.Length >= hiddenSize;

        int totalAssignments = seqLen * numExpertsPerTok;

        // ────────────── Pooled scratch buffers ──────────────
        // Per-(token,slot) down-projected outputs, keyed by t*k + slot. Final
        // accumulation indexes from this table.
        float[] scatterDownBuf = ArrayPool<float>.Shared.Rent(totalAssignments * hiddenSize);

        // Shared-expert scratch.
        int sharedBatch = hasSharedExpert ? seqLen : 0;
        float[]? sharedGateBatchBuf = null;
        float[]? sharedUpBatchBuf = null;
        float[]? sharedSiluBatchBuf = null;
        float[]? sharedDownBatchBuf = null;
        float[]? sharedScaleBuf = null;
        if (hasSharedExpert)
        {
            sharedGateBatchBuf = ArrayPool<float>.Shared.Rent(sharedBatch * sharedIntermediateSize);
            sharedUpBatchBuf = ArrayPool<float>.Shared.Rent(sharedBatch * sharedIntermediateSize);
            sharedSiluBatchBuf = ArrayPool<float>.Shared.Rent(sharedBatch * sharedIntermediateSize);
            sharedDownBatchBuf = ArrayPool<float>.Shared.Rent(sharedBatch * hiddenSize);
            sharedScaleBuf = ArrayPool<float>.Shared.Rent(sharedBatch);
        }

        float[] accBuf = ArrayPool<float>.Shared.Rent(hiddenSize);

        try
        {
            // ────────────── Per-expert batched SwiGLU (only TOUCHED experts) ──────────────
            // Outer loop walks uniqueExperts in ascending id order. Per-expert state
            // (gather/gate/up/silu/down scratch + optional Q8 input scratch) is owned by
            // the worker — when parallelised each thread rents its own. Per-expert writes
            // hit disjoint (token, slot) rows in scatterDown by construction.
            bool sharedDone = false;
            fixed (float* hiddenPtr = hidden)
            fixed (float* scatterDownPtr = scatterDownBuf)
            fixed (float* sharedDownOut = sharedDownBatchBuf)
            {
                // Snapshot pointers + sizes the worker captures.
                var workerCtx = new RoutedExpertWorkerCtx
                {
                    HiddenPtr = hiddenPtr,
                    ScatterDownPtr = scatterDownPtr,

                    GateExpsRawBase = gateExpsRawBase,
                    GateExpsQt = gateExpsQt,
                    GateExpsRowBytes = gateExpsRowBytes,
                    UpExpsRawBase = upExpsRawBase,
                    UpExpsQt = upExpsQt,
                    UpExpsRowBytes = upExpsRowBytes,
                    DownExpsRawBase = downExpsRawBase,
                    DownExpsQt = downExpsQt,
                    DownExpsRowBytes = downExpsRowBytes,

                    SeqLen = seqLen,
                    HiddenSize = hiddenSize,
                    IntermediateSize = intermediateSize,
                    NumExpertsPerTok = numExpertsPerTok,
                    UseGeGLU = useGeGLU,
                    PackedLegacy = packedLegacyExperts,
                    GateScale = gateExpsScale,
                    UpScale = upExpsScale,
                    DownScale = downExpsScale,
                };

                // An ungated raw-quant single shared expert can ride in the decode path's two dispatches (#1159).
                bool sharedFusable = hasSharedExpert && numSharedExperts == 1 && !hasSharedGate
                    && sharedGateProj[0] == 0 && sharedUpProj[0] == 0 && sharedDownProj[0] == 0
                    && sharedGateRaw.Length > 0 && sharedUpRaw.Length > 0 && sharedDownRaw.Length > 0;
                var sharedN1 = sharedFusable
                    ? new DecodeN1Shared
                    {
                        Gate = sharedGateRaw[0], Up = sharedUpRaw[0], Down = sharedDownRaw[0],
                        GateQt = sharedGateRawQt, UpQt = sharedUpRawQt, DownQt = sharedDownRawQt,
                        Intermediate = sharedIntermediateSize, Out = sharedDownOut, Layer = loraLayer,
                        GateScale = sharedGateScale, UpScale = sharedUpScale, DownScale = sharedDownScale,
                    }
                    : default;
                if (seqLen == 1 && threadPool is not null && loraAdapter is null
                    && gateExpsF32Ptrs.IsEmpty && upExpsF32Ptrs.IsEmpty && downExpsF32Ptrs.IsEmpty
                    && TryExecuteRoutedDecodeN1(
                        hiddenPtr, scatterDownPtr,
                        gateExpsRawBase, gateExpsQt, gateExpsRowBytes,
                        upExpsRawBase, upExpsQt, upExpsRowBytes,
                        downExpsRawBase, downExpsQt, downExpsRowBytes,
                        bucketCursors, bucketSlots, uniqueExperts, uniqueExpertCount,
                        numExpertsPerTok, hiddenSize, intermediateSize, useGeGLU, threadPool, packedLegacyExperts,
                        sharedN1, gateExpsScale, upExpsScale, downExpsScale, out sharedDone))
                {
                    // Decode fast path ran: two pool dispatches for the whole layer (see TryExecuteRoutedDecodeN1).
                }
                else if (threadPool is null || uniqueExpertCount < 2)
                {
                    // Serial path — bit-identity with the historical ascending-id loop.
                    for (int u = 0; u < uniqueExpertCount; u++)
                    {
                        int e = uniqueExperts[u];
                        ProcessRoutedExpert(
                            workerCtx, e,
                            bucketCursors, bucketTokens, bucketSlots,
                            gateExpsF32Ptrs, upExpsF32Ptrs, downExpsF32Ptrs,
                            loraAdapter, loraLayer, threadPool: null);
                    }
                }
                else
                {
                    // Outer Parallel.For over touched experts. Inner GEMMs pass pool=null
                    // to avoid oversubscription. The per-(t,slot) scatter targets are
                    // disjoint by construction, so no synchronisation is needed.
                    // Span<T> can't be captured by a closure, so copy the routing arrays
                    // into managed arrays the lambda can close over.
                    ProcessExpertsParallel(
                        workerCtx, bucketCursors, bucketTokens, bucketSlots, uniqueExperts, uniqueExpertCount,
                        gateExpsF32Ptrs, upExpsF32Ptrs, downExpsF32Ptrs, loraAdapter, loraLayer);
                }
            }

            // ────────────── Shared-expert batched compute (F32, or the raw quant view when the F32 slot is 0) ──────────────
            long _ps = CpuStageProf.T();
            if (sharedDone)
            {
                sharedScaleBuf![0] = 1.0f;   // ungated: the fused decode path already wrote the shared down row
            }
            else if (hasSharedExpert)
            {
                fixed (float* hiddenPtr = hidden)
                fixed (float* sgBatch = sharedGateBatchBuf)
                fixed (float* suBatch = sharedUpBatchBuf)
                fixed (float* ssBatch = sharedSiluBatchBuf)
                fixed (float* sdBatch = sharedDownBatchBuf)
                fixed (float* sharedGatePtr = sharedExpertGate)
                {
                    for (int k = 0; k < numSharedExperts; k++)
                    {
                        SharedProjection(sharedGateProj[k], sharedGateRaw, sharedGateRawQt, k, hiddenPtr, sgBatch,
                            sharedIntermediateSize, hiddenSize, seqLen, threadPool, packedLegacyExperts, sharedGateScale);
                        SharedProjection(sharedUpProj[k], sharedUpRaw, sharedUpRawQt, k, hiddenPtr, suBatch,
                            sharedIntermediateSize, hiddenSize, seqLen, threadPool, packedLegacyExperts, sharedUpScale);
                        if (sharedLora && loraAdapter is not null)
                        {
                            // #2121: the shared expert's delta is added after the projection's own output scale (the #2124 order), before SwiGLU.
                            if (numSharedExperts == 1)
                            {
                                ApplyLoraDelta(loraAdapter, loraLayer, SharedGateSite, hiddenPtr, sgBatch, seqLen, hiddenSize, sharedIntermediateSize);
                                ApplyLoraDelta(loraAdapter, loraLayer, SharedUpSite, hiddenPtr, suBatch, seqLen, hiddenSize, sharedIntermediateSize);
                                // The HF DeepSeek name of the same fused MLP (n_shared experts already fused into this one expert by the loader): an adapter carries one spelling, the other is a no-op.
                                ApplyLoraDelta(loraAdapter, loraLayer, SharedExpertsGateSite, hiddenPtr, sgBatch, seqLen, hiddenSize, sharedIntermediateSize);
                                ApplyLoraDelta(loraAdapter, loraLayer, SharedExpertsUpSite, hiddenPtr, suBatch, seqLen, hiddenSize, sharedIntermediateSize);
                            }
                            else
                            {
                                // #2143: SEVERAL shared experts: the adapter's mlp.shared_experts.{gate,up}_proj is ONE fused projection of width n*sI; expert k owns output rows [k*sI,(k+1)*sI).
                                ApplyLoraDeltaOutputSlice(loraAdapter, loraLayer, SharedExpertsGateSite, hiddenPtr, sgBatch, seqLen, hiddenSize, numSharedExperts * sharedIntermediateSize, k * sharedIntermediateSize, sharedIntermediateSize);
                                ApplyLoraDeltaOutputSlice(loraAdapter, loraLayer, SharedExpertsUpSite, hiddenPtr, suBatch, seqLen, hiddenSize, numSharedExperts * sharedIntermediateSize, k * sharedIntermediateSize, sharedIntermediateSize);
                            }
                        }

                        var sharedGateSpanBatch = new Span<float>(sgBatch, seqLen * sharedIntermediateSize);
                        var sharedUpSpanBatch = new Span<float>(suBatch, seqLen * sharedIntermediateSize);
                        var sharedSiluSpanBatch = new Span<float>(ssBatch, seqLen * sharedIntermediateSize);
                        for (int t = 0; t < seqLen; t++)
                        {
                            int off = t * sharedIntermediateSize;
                            var gSlice = sharedGateSpanBatch.Slice(off, sharedIntermediateSize);
                            var uSlice = sharedUpSpanBatch.Slice(off, sharedIntermediateSize);
                            var oSlice = sharedSiluSpanBatch.Slice(off, sharedIntermediateSize);
                            if (useGeGLU)
                                FusedOps.GeGLUTanh(gSlice, uSlice, oSlice);
                            else
                                FusedOps.SwiGLU(gSlice, uSlice, oSlice);
                        }

                        if (ActivationRangeProbe.On) ActivationRangeProbe.Record(loraLayer, "shexp_down_in", ssBatch, (long)seqLen * sharedIntermediateSize);
                        if (k == 0)
                        {
                            SharedProjection(sharedDownProj[k], sharedDownRaw, sharedDownRawQt, k, ssBatch, sdBatch,
                                hiddenSize, sharedIntermediateSize, seqLen, threadPool, packedLegacyExperts, sharedDownScale);
                            if (sharedLora && loraAdapter is not null && numSharedExperts == 1)   // before the sigmoid shared-expert gate scales the row
                            {
                                ApplyLoraDelta(loraAdapter, loraLayer, SharedDownSite, ssBatch, sdBatch, seqLen, sharedIntermediateSize, hiddenSize);
                                ApplyLoraDelta(loraAdapter, loraLayer, SharedExpertsDownSite, ssBatch, sdBatch, seqLen, sharedIntermediateSize, hiddenSize);
                            }
                            else if (sharedLora && loraAdapter is not null)   // #2143: expert 0's input-column block of the fused down factor
                                ApplyLoraDeltaInputSlice(loraAdapter, loraLayer, SharedExpertsDownSite, ssBatch, sdBatch, seqLen, numSharedExperts * sharedIntermediateSize, k * sharedIntermediateSize, sharedIntermediateSize, hiddenSize);
                        }
                        else
                        {
                            float[] tmp = ArrayPool<float>.Shared.Rent(seqLen * hiddenSize);
                            try
                            {
                                fixed (float* tmpPtr = tmp)
                                {
                                    SharedProjection(sharedDownProj[k], sharedDownRaw, sharedDownRawQt, k, ssBatch, tmpPtr,
                                        hiddenSize, sharedIntermediateSize, seqLen, threadPool, packedLegacyExperts, sharedDownScale);
                                    if (sharedLora && loraAdapter is not null)   // #2143: expert k's input-column block of the fused down factor, on its own down output
                                        ApplyLoraDeltaInputSlice(loraAdapter, loraLayer, SharedExpertsDownSite, ssBatch, tmpPtr, seqLen, numSharedExperts * sharedIntermediateSize, k * sharedIntermediateSize, sharedIntermediateSize, hiddenSize);
                                }
                                TensorPrimitives.Add(
                                    new ReadOnlySpan<float>(sdBatch, seqLen * hiddenSize),
                                    tmp.AsSpan(0, seqLen * hiddenSize),
                                    new Span<float>(sdBatch, seqLen * hiddenSize));
                            }
                            finally
                            {
                                ArrayPool<float>.Shared.Return(tmp);
                            }
                        }
                    }

                    // #2131: the shared-expert gate vector's LoRA delta (hidden -> 1) joins the gate LOGIT, before the sigmoid.
                    float[]? gateDeltaBuf = null;
                    if (hasSharedGate && sharedLora && loraAdapter is not null && loraLayer >= 0 && loraAdapter.GetLayerWeights(loraLayer, SharedExpertGateVectorSite) is not null)
                    {
                        gateDeltaBuf = ArrayPool<float>.Shared.Rent(seqLen);
                        Array.Clear(gateDeltaBuf, 0, seqLen);
                        fixed (float* gd = gateDeltaBuf)
                            ApplyLoraDelta(loraAdapter, loraLayer, SharedExpertGateVectorSite, hiddenPtr, gd, seqLen, hiddenSize, 1);
                    }
                    for (int t = 0; t < seqLen; t++)
                    {
                        float scale = 1.0f;
                        if (hasSharedGate)
                        {
                            float* x = hiddenPtr + t * hiddenSize;
                            float logit = 0f;
                            for (int j = 0; j < hiddenSize; j++)
                                logit += sharedGatePtr[j] * x[j];
                            if (gateDeltaBuf is not null) logit += gateDeltaBuf[t];
                            scale = 1.0f / (1.0f + PortableMath.Exp(-logit));
                        }
                        sharedScaleBuf![t] = scale;
                    }
                    if (gateDeltaBuf is not null) ArrayPool<float>.Shared.Return(gateDeltaBuf);
                                    }
            }

            CpuStageProf.E(14, _ps);

            // ────────────── Final in-order accumulation ──────────────
            var acc = accBuf.AsSpan(0, hiddenSize);
            fixed (float* outPtr = output)
            fixed (float* scatterDownPtr = scatterDownBuf)
            {
                if (hasSharedExpert)
                {
                    fixed (float* sdPtr = sharedDownBatchBuf)
                    {
                        FinalAccumulate(
                            scatterDownPtr, sdPtr, sharedScaleBuf!,
                            assignWeight, outPtr, acc,
                            seqLen, numExpertsPerTok, hiddenSize, hasShared: true);
                    }
                }
                else
                {
                    FinalAccumulate(
                        scatterDownPtr, null, null,
                        assignWeight, outPtr, acc,
                        seqLen, numExpertsPerTok, hiddenSize, hasShared: false);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scatterDownBuf);
            if (sharedGateBatchBuf is not null) ArrayPool<float>.Shared.Return(sharedGateBatchBuf);
            if (sharedUpBatchBuf is not null) ArrayPool<float>.Shared.Return(sharedUpBatchBuf);
            if (sharedSiluBatchBuf is not null) ArrayPool<float>.Shared.Return(sharedSiluBatchBuf);
            if (sharedDownBatchBuf is not null) ArrayPool<float>.Shared.Return(sharedDownBatchBuf);
            if (sharedScaleBuf is not null) ArrayPool<float>.Shared.Return(sharedScaleBuf);
            ArrayPool<float>.Shared.Return(accBuf);
        }
    }

    /// <summary>Test seam (null in production): called once per <see cref="Route"/> with the router format actually read (F32, Q8_0 or BF16), so a test can prove a host or a CPU-placed layer takes the narrow router (#2239).</summary>
    public static Action<QuantizationType>? RouterFormatTap { get; set; }

    /// <summary>Test seam (#2239): receives each <see cref="Route"/> call's router input rows <c>[seqLen, hidden]</c> and the raw router logits <c>[seqLen, numExperts]</c> (before LoRA, bias, softmax and top-k), so a candidate router format can be compared with the one in use on IDENTICAL inputs. Null in production (one null check).</summary>
    public delegate void RouterLogitsTapCallback(ReadOnlySpan<float> hidden, ReadOnlySpan<float> logits, int seqLen, int numExperts);

    /// <summary>See <see cref="RouterLogitsTapCallback"/>.</summary>
    public static RouterLogitsTapCallback? RouterLogitsTap { get; set; }

    private struct RouterLogitsCtx
    {
        public float* Gate;
        public float* Hidden;
        public float* Logits;
        public int NumExperts;
        public int HiddenSize;
        public int SeqLen;
    }

    /// <summary>Router rows to keep hot while every token is dotted against them (8 KiB per row at Flint's 2048).</summary>
    private const int RouterRowTile = 8;

    private static void RouterLogitsWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var c = ref Unsafe.AsRef<RouterLogitsCtx>((void*)ctxPtr);
        ComputeThreadPool.PartitionRange(c.NumExperts, threadIdx, threadCount, out int start, out int end);
        int k = c.HiddenSize;
        for (int r0 = start; r0 < end; r0 += RouterRowTile)
        {
            int r1 = Math.Min(end, r0 + RouterRowTile);
            for (int t = 0; t < c.SeqLen; t++)
            {
                var x = new ReadOnlySpan<float>(c.Hidden + (long)t * k, k);
                float* logits = c.Logits + (long)t * c.NumExperts;
                for (int r = r0; r < r1; r++)
                    logits[r] = TensorPrimitives.Dot(new ReadOnlySpan<float>(c.Gate + (long)r * k, k), x);
            }
        }
    }

    /// <summary>
    /// Per-expert worker context — captured as a value type by the per-expert loop body
    /// so it can be passed to both the serial loop and the <see cref="System.Threading.Tasks.Parallel.For(int, int, Action{int})"/>
    /// closure without boxing.
    /// </summary>
    private struct RoutedExpertWorkerCtx
    {
        public float* HiddenPtr;
        public float* ScatterDownPtr;

        public nint GateExpsRawBase;
        public QuantizationType GateExpsQt;
        public long GateExpsRowBytes;
        public nint UpExpsRawBase;
        public QuantizationType UpExpsQt;
        public long UpExpsRowBytes;
        public nint DownExpsRawBase;
        public QuantizationType DownExpsQt;
        public long DownExpsRowBytes;

        public int SeqLen;
        public int HiddenSize;
        public int IntermediateSize;
        public int NumExpertsPerTok;
        /// <summary>When true, experts apply GeGLU (tanh-approx GELU) instead of SwiGLU.</summary>
        public bool UseGeGLU;
        public bool PackedLegacy;
        /// <summary>Per-expert output scales of the gate/up/down banks (NVFP4 <c>.scale</c>); null = none.</summary>
        public float[]? GateScale, UpScale, DownScale;
    }

    /// <summary>
    /// The threadless-pool expert fan-out (outer <see cref="System.Threading.Tasks.Parallel.For(int, int, Action{int})"/>). Lives in its own method
    /// so the closure object (it captures <c>loraAdapter</c> / <c>loraLayer</c>, i.e. method parameters) is created only when this branch runs:
    /// the C# compiler allocates a display class for captured parameters at the entry of the declaring method, which made every serial
    /// call of <see cref="ExecuteRoutedFromAssignments"/> allocate 32 bytes.
    /// </summary>
    private static void ProcessExpertsParallel(
        RoutedExpertWorkerCtx ctx,
        ReadOnlySpan<int> bucketCursors, ReadOnlySpan<int> bucketTokens, ReadOnlySpan<int> bucketSlots,
        ReadOnlySpan<int> uniqueExperts, int uniqueExpertCount,
        ReadOnlySpan<nint> gateExpsF32Ptrs, ReadOnlySpan<nint> upExpsF32Ptrs, ReadOnlySpan<nint> downExpsF32Ptrs,
        ILoraAdapter? loraAdapter, int loraLayer)
    {
        // Outer Parallel.For over touched experts. Inner GEMMs pass pool=null to avoid oversubscription. The per-(t,slot) scatter
        // targets are disjoint by construction, so no synchronisation is needed. Span<T> can't be captured by a closure, so copy the
        // routing arrays into managed arrays the lambda can close over.
        int[] bucketCursorsArr = bucketCursors.ToArray();
        int[] bucketTokensArr = bucketTokens.ToArray();
        int[] bucketSlotsArr = bucketSlots.ToArray();
        int[] uniqueExpertsArr = uniqueExperts.Slice(0, uniqueExpertCount).ToArray();
        nint[] gateF32Arr = gateExpsF32Ptrs.ToArray();
        nint[] upF32Arr = upExpsF32Ptrs.ToArray();
        nint[] downF32Arr = downExpsF32Ptrs.ToArray();
        var ctxCopy = ctx;

        System.Threading.Tasks.Parallel.For(0, uniqueExpertCount, u =>
        {
            int e = uniqueExpertsArr[u];
            // Each Parallel.For iteration is independent: disjoint scatter rows.
            ProcessRoutedExpert(
                ctxCopy, e,
                bucketCursorsArr, bucketTokensArr, bucketSlotsArr,
                gateF32Arr, upF32Arr, downF32Arr,
                loraAdapter, loraLayer, threadPool: null);
        });
    }

    /// <summary>
    /// Process one routed expert: gather assigned token rows, run gate/up/down GEMMs
    /// (quantized-direct when possible, F32 fallback otherwise), apply SwiGLU, and scatter
    /// the per-(token,slot) down output into the shared scatter table. Pure function in
    /// the bucket arrays — safe to invoke concurrently across distinct expert ids.
    /// </summary>
    [SkipLocalsInit]
    private static void ProcessRoutedExpert(
        RoutedExpertWorkerCtx ctx, int e,
        ReadOnlySpan<int> bucketCursors, ReadOnlySpan<int> bucketTokens, ReadOnlySpan<int> bucketSlots,
        ReadOnlySpan<nint> gateExpsF32Ptrs, ReadOnlySpan<nint> upExpsF32Ptrs, ReadOnlySpan<nint> downExpsF32Ptrs,
        ILoraAdapter? loraAdapter, int loraLayer, ComputeThreadPool? threadPool)
    {
        int start = bucketCursors[e];
        int end = bucketCursors[e + 1];
        int batch = end - start;
        if (batch == 0) return;

        int hiddenSize = ctx.HiddenSize;
        int intermediateSize = ctx.IntermediateSize;
        int numExpertsPerTok = ctx.NumExpertsPerTok;

        long _p0 = CpuStageProf.T();
        // Rent per-call buffers from ArrayPool — worker-local, returned in finally.
        float[] batchInBuf = ArrayPool<float>.Shared.Rent(batch * hiddenSize);
        float[] gateBatchBuf = ArrayPool<float>.Shared.Rent(batch * intermediateSize);
        float[] upBatchBuf = ArrayPool<float>.Shared.Rent(batch * intermediateSize);
        float[] siluBatchBuf = ArrayPool<float>.Shared.Rent(batch * intermediateSize);
        float[] downBatchBuf = ArrayPool<float>.Shared.Rent(batch * hiddenSize);
        float[] downScaleBuf = ArrayPool<float>.Shared.Rent(batch);

        // Optional Q8 pre-quantized input scratch — sized for the largest pre-quant format
        // we might need across gate/up (k=hiddenSize) and down (k=intermediateSize).
        // Computed up-front so the pin lifetime covers all GEMMs that consume it.
        bool gateUpUsesF32Resolved = (ctx.GateExpsQt == QuantizationType.F32 && gateExpsF32Ptrs.Length > e)
                                  || (ctx.UpExpsQt == QuantizationType.F32 && upExpsF32Ptrs.Length > e);
        bool gateUpShareQt = !gateUpUsesF32Resolved && ctx.GateExpsQt == ctx.UpExpsQt;
        int prequantBytes = gateUpShareQt && (ctx.PackedLegacy || !IsPackedLegacyQuant(ctx.GateExpsQt))
            ? ComputePrequantBytes(ctx.GateExpsQt, hiddenSize, batch)
            : 0;
        // Always rent at least 1 byte so the fixed-pointer pin is well-defined; we only
        // populate when prequantBytes > 0.
        byte[] prequantInputBuf = ArrayPool<byte>.Shared.Rent(Math.Max(prequantBytes, 1));

        try
        {
            float* hiddenPtr = ctx.HiddenPtr;
            float* scatterDownPtr = ctx.ScatterDownPtr;

            fixed (float* batchInPtr = batchInBuf)
            fixed (float* gateBatchPtr = gateBatchBuf)
            fixed (float* upBatchPtr = upBatchBuf)
            fixed (float* siluBatchPtr = siluBatchBuf)
            fixed (float* downBatchPtr = downBatchBuf)
            fixed (byte* prequantPtr = prequantInputBuf)
            {
                // ── Gather assigned token rows into batchIn[0..batch, :] ──────
                for (int b = 0; b < batch; b++)
                {
                    int t = bucketTokens[start + b];
                    Buffer.MemoryCopy(
                        hiddenPtr + (long)t * hiddenSize,
                        batchInPtr + (long)b * hiddenSize,
                        hiddenSize * sizeof(float),
                        hiddenSize * sizeof(float));
                }

                // Resolve per-expert weight pointers. F32 uses explicit per-expert array;
                // quant types use base + e * row stride.
                bool gateUsesF32 = ctx.GateExpsQt == QuantizationType.F32 && gateExpsF32Ptrs.Length > e;
                bool upUsesF32 = ctx.UpExpsQt == QuantizationType.F32 && upExpsF32Ptrs.Length > e;
                bool downUsesF32 = ctx.DownExpsQt == QuantizationType.F32 && downExpsF32Ptrs.Length > e;

                nint gatePtr = gateUsesF32
                    ? gateExpsF32Ptrs[e]
                    : ctx.GateExpsRawBase + (nint)(e * ctx.GateExpsRowBytes);
                nint upPtr = upUsesF32
                    ? upExpsF32Ptrs[e]
                    : ctx.UpExpsRawBase + (nint)(e * ctx.UpExpsRowBytes);
                nint downPtr = downUsesF32
                    ? downExpsF32Ptrs[e]
                    : ctx.DownExpsRawBase + (nint)(e * ctx.DownExpsRowBytes);

                // Pre-quantize once per K dimension when gate and up share the same
                // K dim (hiddenSize) and Q8 staging format. Stays pinned via the
                // outer fixed block above so the GEMM kernels can dereference it.
                byte* preQuantGateUp = null;
                if (prequantBytes > 0)
                {
                    QuantizeBatchForWeightQt(ctx.GateExpsQt, batchInPtr, prequantPtr, hiddenSize, batch);
                    preQuantGateUp = prequantPtr;
                }

                CpuStageProf.E(9, _p0); _p0 = CpuStageProf.T();
                // ── gate = batchIn × W1 (gate_proj) ───────────────────────────
                DispatchGemm(
                    ctx.GateExpsQt, gatePtr, batchInPtr, gateBatchPtr,
                    intermediateSize, hiddenSize, batch,
                    preQuantGateUp, threadPool, ctx.PackedLegacy);

                // ── up = batchIn × W3 (up_proj) ───────────────────────────────
                DispatchGemm(
                    ctx.UpExpsQt, upPtr, batchInPtr, upBatchPtr,
                    intermediateSize, hiddenSize, batch,
                    preQuantGateUp, threadPool, ctx.PackedLegacy);

                // Per-expert NVFP4 output scale (llama.cpp build_lora_mm_id: res = mul_mat_id(w, x) * scale[expert]).
                if (ctx.GateScale is not null)
                    ScaleInPlace(gateBatchPtr, (long)batch * intermediateSize, ctx.GateScale[e]);
                if (ctx.UpScale is not null)
                    ScaleInPlace(upBatchPtr, (long)batch * intermediateSize, ctx.UpScale[e]);

                // The projection name is a string built per call: only build it when an adapter is actually attached.
                if (loraAdapter is not null)
                {
                    ApplyLoraDelta(loraAdapter, loraLayer, ExpertProjectionName(e, "gate_proj"),
                        batchInPtr, gateBatchPtr, batch, hiddenSize, intermediateSize);
                    ApplyLoraDelta(loraAdapter, loraLayer, ExpertProjectionName(e, "up_proj"),
                        batchInPtr, upBatchPtr, batch, hiddenSize, intermediateSize);
                }

                CpuStageProf.E(10, _p0); _p0 = CpuStageProf.T();
                // ── Per-row gate fuse (GeGLU for Gemma 4, SwiGLU otherwise) ──
                var gateBatchSpan = new Span<float>(gateBatchPtr, batch * intermediateSize);
                var upBatchSpan = new Span<float>(upBatchPtr, batch * intermediateSize);
                var siluBatchSpan = new Span<float>(siluBatchPtr, batch * intermediateSize);
                for (int b = 0; b < batch; b++)
                {
                    int off = b * intermediateSize;
                    var gSlice = gateBatchSpan.Slice(off, intermediateSize);
                    var uSlice = upBatchSpan.Slice(off, intermediateSize);
                    var oSlice = siluBatchSpan.Slice(off, intermediateSize);
                    if (ctx.UseGeGLU)
                        FusedOps.GeGLUTanh(gSlice, uSlice, oSlice);
                    else
                        FusedOps.SwiGLU(gSlice, uSlice, oSlice);
                }

                if (ActivationRangeProbe.On) ActivationRangeProbe.Record(loraLayer, "moe_down_in", siluBatchPtr, (long)batch * intermediateSize);
                // F16-safe down input (llama.cpp build_amax_src1_f16); undone per row in the scatter below.
                for (int b = 0; b < batch; b++)
                    downScaleBuf[b] = RescaleDownInputForF16Sums(siluBatchPtr + (long)b * intermediateSize, intermediateSize);

                CpuStageProf.E(11, _p0); _p0 = CpuStageProf.T();
                // ── down = silu × W2 (down_proj) ─────────────────────────────
                // K=intermediateSize differs from gate/up (K=hiddenSize) so the pre-quantized
                // input is not reusable here — let the kernel quantize internally. This is one
                // tiled QuantizeF32ToQ8_K over (batch × intermediate), small next to the matmul.
                DispatchGemm(
                    ctx.DownExpsQt, downPtr, siluBatchPtr, downBatchPtr,
                    hiddenSize, intermediateSize, batch,
                    preQuantizedInput: null, threadPool, ctx.PackedLegacy);

                // Per-expert NVFP4 output scale belongs to the base GEMM only (#2124): apply it BEFORE the LoRA delta, as gate/up do
                // (and Vulkan), so the delta is not scaled by it. The F16-range rescale below stays in the scatter: it multiplies
                // base and delta alike because the delta is computed from the same rescaled input.
                if (ctx.DownScale is not null)
                    ScaleInPlace(downBatchPtr, (long)batch * hiddenSize, ctx.DownScale[e]);

                if (loraAdapter is not null)
                    ApplyLoraDelta(loraAdapter, loraLayer, ExpertProjectionName(e, "down_proj"),
                        siluBatchPtr, downBatchPtr, batch, intermediateSize, hiddenSize);

                CpuStageProf.E(12, _p0); _p0 = CpuStageProf.T();
                // ── Scatter down rows to scatterDown[(t*k+slot)*H] ───────────
                for (int b = 0; b < batch; b++)
                {
                    int t = bucketTokens[start + b];
                    int slot = bucketSlots[start + b];
                    var src = new ReadOnlySpan<float>(downBatchPtr + (long)b * hiddenSize, hiddenSize);
                    var dst = new Span<float>(scatterDownPtr + (long)(t * numExpertsPerTok + slot) * hiddenSize, hiddenSize);
                    // F16-range rescale (a power of two, exact); the per-expert NVFP4 scale was applied above, before the LoRA delta.
                    float rowScale = downScaleBuf[b];
                    if (rowScale != 1f)
                        TensorPrimitives.Multiply(src, rowScale, dst);
                    else
                        src.CopyTo(dst);
                }
                CpuStageProf.E(13, _p0);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(batchInBuf);
            ArrayPool<float>.Shared.Return(gateBatchBuf);
            ArrayPool<float>.Shared.Return(upBatchBuf);
            ArrayPool<float>.Shared.Return(siluBatchBuf);
            ArrayPool<float>.Shared.Return(downBatchBuf);
            ArrayPool<float>.Shared.Return(downScaleBuf);
            ArrayPool<byte>.Shared.Return(prequantInputBuf);
        }
    }

    /// <summary>
    /// One shared-expert projection <c>C[n,m] = B[n,k] × W[m,k]^T</c>: the F32 copy when present, otherwise the raw GGUF
    /// quant view through <see cref="DispatchGemm"/> (no widened copy of the weights).
    /// </summary>
    /// <param name="f32">F32 weight pointer, or 0 when only the raw view exists.</param>
    /// <param name="raw">Raw quant pointers per shared expert.</param>
    /// <param name="rawQt">Storage type of <paramref name="raw"/>.</param>
    /// <param name="index">Shared-expert index.</param>
    /// <param name="b">Input activations [n × k].</param>
    /// <param name="c">Output [n × m].</param>
    /// <param name="m">Output rows.</param>
    /// <param name="k">Inner dimension.</param>
    /// <param name="n">Token count.</param>
    /// <param name="pool">Optional thread pool.</param>
    /// <param name="packedLegacy">Packed x Q8_1 dot for legacy quants (see <see cref="DispatchGemm"/>).</param>
    /// <param name="scale">Per-tensor output scale (<c>X.scale</c>, NVFP4); 1 = none.</param>
    private static void SharedProjection(nint f32, ReadOnlySpan<nint> raw, QuantizationType rawQt, int index,
        float* b, float* c, int m, int k, int n, ComputeThreadPool? pool, bool packedLegacy, float scale = 1f)
    {
        if (f32 != 0)
        {
            MatMul.GemmF32((float*)f32, b, c, m, k, n);
        }
        else
        {
            if (raw.Length <= index || raw[index] == 0)
                throw new InvalidOperationException($"Shared expert {index} has neither F32 nor raw quantised weights.");
            DispatchGemm(rawQt, raw[index], b, c, m, k, n, preQuantizedInput: null, pool, packedLegacy);
        }
        ScaleInPlace(c, (long)n * m, scale);
    }

    /// <summary>Multiplies <paramref name="count"/> floats at <paramref name="p"/> by <paramref name="scale"/> in place; a scale of exactly 1 is a no-op.</summary>
    internal static void ScaleInPlace(float* p, long count, float scale)
    {
        if (scale == 1f) return;
        var span = new Span<float>(p, checked((int)count));
        TensorPrimitives.Multiply(span, scale, span);
    }

    /// <summary>
    /// Keeps a routed-expert down-projection input row inside F16 range for the Q8 activation block sums (llama.cpp
    /// <c>build_amax_src1_f16</c>, applied there to Flint / Mistral4 / Mellum): when <c>max|row| &gt; 1024</c> the row is divided by
    /// <c>e = 2^ceil(log2(max|row| / 1024))</c>, leaving x32 headroom for the F16 sum of a 32-value Q8_1 block; the caller multiplies
    /// the projected row by the returned <c>e</c>. A power of two is exact in both directions, so rows at or below 1024 are untouched
    /// and every other row gives the same result as unscaled maths would without the overflow (Flint reaches ~13000, whose Q8_1
    /// block sum overflows F16 to inf and turns the layer into NaN).
    /// </summary>
    /// <param name="row">Row to rescale in place.</param>
    /// <param name="n">Row length.</param>
    /// <returns>The factor to multiply the projected row by (1 when untouched).</returns>
    internal static float RescaleDownInputForF16Sums(float* row, int n)
    {
        var span = new Span<float>(row, n);
        float amax = MathF.Abs(TensorPrimitives.MaxMagnitude((ReadOnlySpan<float>)span));
        if (!(amax > 1024f))
            return 1f;
        int k = Math.Clamp((int)MathF.Ceiling(MathF.Log2(amax / 1024f)), 0, 127);
        float e = MathF.ScaleB(1f, k);
        TensorPrimitives.Multiply(span, MathF.ScaleB(1f, -k), span);
        return e;
    }

    private static bool IsPackedLegacyQuant(QuantizationType qt)
        => qt is QuantizationType.Q4_0 or QuantizationType.Q4_1 or QuantizationType.Q5_1 or QuantizationType.IQ4_NL;

    /// <summary>
    /// Total byte size of a pre-quantized batch of <paramref name="batch"/> rows
    /// of <paramref name="k"/> elements for the Q8 staging type that pairs with
    /// the given weight quant type. Returns 0 when the weight quant type has no
    /// pre-quant fast path (F32 / F16 / IQ families fall through GemmDequantFallback).
    /// </summary>
    private static int ComputePrequantBytes(QuantizationType wQt, int k, int batch)
    {
        switch (wQt)
        {
            case QuantizationType.NVFP4:
                // NVFP4 weight (64-element blocks) × Q8_0 input: 34 bytes per 32-element block.
                if (k % 64 != 0) return 0;
                return batch * (k / 32) * 34;
            case QuantizationType.Q8_0:
                // Q8_0 weight × Q8_0 input: 34 bytes per 32-element block.
                if (k % 32 != 0) return 0;
                return batch * (k / 32) * 34;
            case QuantizationType.Q5_0:
            case QuantizationType.Q4_0:
            case QuantizationType.Q4_1:
            case QuantizationType.Q5_1:
            case QuantizationType.IQ4_NL:
                // Legacy weights × Q8_1 input: 36 bytes per 32-element block.
                if (k % 32 != 0) return 0;
                return batch * (k / 32) * 36;
            case QuantizationType.Q2_K:
            case QuantizationType.Q3_K:
            case QuantizationType.IQ4_XS:
            case QuantizationType.IQ2_XXS:
            case QuantizationType.IQ2_XS:
            case QuantizationType.IQ2_S:
            case QuantizationType.IQ3_XXS:
            case QuantizationType.IQ3_S:
            case QuantizationType.IQ1_M:
            case QuantizationType.IQ1_S:
            case QuantizationType.Q4_K:
            case QuantizationType.Q5_K:
            case QuantizationType.Q6_K:
                // K-quant weight × Q8_K input: 292 bytes per 256-element super-block.
                if (k % 256 != 0) return 0;
                return batch * (k / 256) * MatMul.Q8_K_BlockBytes;
            default:
                return 0;
        }
    }

    /// <summary>
    /// Quantize <paramref name="batch"/> input rows of <paramref name="k"/> F32 elements
    /// into the Q8 staging format matching <paramref name="wQt"/>, writing per-row Q8
    /// blocks back-to-back into <paramref name="dest"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void QuantizeBatchForWeightQt(QuantizationType wQt, float* src, byte* dest, int k, int batch)
    {
        switch (wQt)
        {
            case QuantizationType.NVFP4:
            case QuantizationType.Q8_0:
                {
                    int rowBytes = (k / 32) * 34;
                    for (int b = 0; b < batch; b++)
                        MatMul.QuantizeF32ToQ8_0(src + b * k, dest + b * rowBytes, k);
                    break;
                }
            case QuantizationType.Q5_0:
            case QuantizationType.Q4_0:
            case QuantizationType.Q4_1:
            case QuantizationType.Q5_1:
            case QuantizationType.IQ4_NL:
                {
                    int rowBytes = (k / 32) * 36;
                    for (int b = 0; b < batch; b++)
                        MatMul.QuantizeF32ToQ8_1(src + b * k, dest + b * rowBytes, k);
                    break;
                }
            case QuantizationType.Q2_K:
            case QuantizationType.Q3_K:
            case QuantizationType.IQ4_XS:
            case QuantizationType.IQ2_XXS:
            case QuantizationType.IQ2_XS:
            case QuantizationType.IQ2_S:
            case QuantizationType.IQ3_XXS:
            case QuantizationType.IQ3_S:
            case QuantizationType.IQ1_M:
            case QuantizationType.IQ1_S:
            case QuantizationType.Q4_K:
            case QuantizationType.Q5_K:
            case QuantizationType.Q6_K:
                {
                    int rowBytes = (k / 256) * MatMul.Q8_K_BlockBytes;
                    for (int b = 0; b < batch; b++)
                        MatMul.QuantizeF32ToQ8_K(src + b * k, dest + b * rowBytes, k);
                    break;
                }
        }
    }

    /// <summary>IQ1_M routed experts use the packed x Q8_K dot (default). <c>DOTLLM_CPU_IQ1M_PACKED=0</c> falls back to dequantize-per-row (A/B baseline).</summary>
    public static bool Iq1MPackedEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_CPU_IQ1M_PACKED") != "0";

    /// <summary>
    /// Diagnostic (#873): when true every quantized expert GEMM dequantizes the weights to F32 and dots them with the UNQUANTIZED F32
    /// activations (no Q8_K/Q8_0 activation quantization) - the "F32-decoded control" that separates activation-quantization noise from
    /// everything else. Slow; default off (env <c>DOTLLM_Q4E_DIAG_F32ACT=1</c>).
    /// </summary>
    public static bool DiagF32Activations { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_Q4E_DIAG_F32ACT") is "1" or "moe";

    /// <summary>Diagnostic (#873): same control for the NON-expert projections (<c>DOTLLM_Q4E_DIAG_F32ACT=1</c> or <c>dense</c>); consulted by the qwen4exp model's dense GEMM.</summary>
    public static bool DiagF32ActivationsDense { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_Q4E_DIAG_F32ACT") is "1" or "dense";

    /// <summary>
    /// Dispatch one weight-quant-typed GEMM <c>C[N,M] = B[N,K] × A[M,K]^T</c>. Routes to
    /// the matching <c>MatMul.GemmQX</c> kernel for supported quant types, falls back to
    /// per-row dequant + <see cref="TensorPrimitives.Dot"/> for everything else.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DispatchGemm(
        QuantizationType qt, nint weights, float* b, float* c,
        int m, int k, int n, byte* preQuantizedInput, ComputeThreadPool? pool, bool packedLegacy = false)
    {
        // A/B switch for the IQ1_M packed arm (#958): DOTLLM_CPU_IQ1M_PACKED=0 restores the generic dequant-per-row path.
        if (qt == QuantizationType.IQ1_M && !Iq1MPackedEnabled)
        {
            MatMul.GemmDequantRows((byte*)weights, qt, b, c, m, k, n, pool);
            return;
        }
        if (DiagF32Activations && qt is not (QuantizationType.F32 or QuantizationType.F16))
        {
            MatMul.GemmDequantRows((byte*)weights, qt, b, c, m, k, n, pool);
            return;
        }
        // #1015: Q4_0 / Q4_1 / Q5_1 / IQ4_NL expert banks: packed x Q8_1 dot (llama.cpp quantises the activations to Q8 for these
        // banks too; the dequantise-to-F32 fallback below is ~10x slower and numerically differs from the reference).
        if (packedLegacy && IsPackedLegacyQuant(qt))
        {
            MatMul.GemmLegacyQuant((byte*)weights, qt, b, c, m, k, n, pool, preQuantizedInput);
            return;
        }
        switch (qt)
        {
            case QuantizationType.F32:
                MatMul.GemmF32((float*)weights, b, c, m, k, n);
                return;
            case QuantizationType.F16:
                MatMul.GemmF16(weights, b, c, m, k, n);
                return;
            case QuantizationType.Q8_0:
                if (pool is not null)
                    MatMul.GemmQ8_0((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                else
                    MatMul.GemmQ8_0((byte*)weights, b, c, m, k, n, preQuantizedInput);
                return;
            case QuantizationType.Q5_0:
                if (pool is not null)
                    MatMul.GemmQ5_0((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                else
                    MatMul.GemmQ5_0((byte*)weights, b, c, m, k, n, preQuantizedInput);
                return;
            // Q2_K/Q3_K are safe here where the packed legacy quants are not (see the note on
            // the default arm): their ComputeRows does not vary with n, so a token's result does
            // not depend on how many others routed to the same expert.
            case QuantizationType.Q2_K:
                if (pool is not null)
                    MatMul.GemmQ2_K((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                else
                    MatMul.GemmQ2_K((byte*)weights, b, c, m, k, n, preQuantizedInput);
                return;
            case QuantizationType.Q3_K:
                if (pool is not null)
                    MatMul.GemmQ3_K((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                else
                    MatMul.GemmQ3_K((byte*)weights, b, c, m, k, n, preQuantizedInput);
                return;
            case QuantizationType.IQ4_XS:
                if (pool is not null)
                    MatMul.GemmIQ4_XS((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                else
                    MatMul.GemmIQ4_XS((byte*)weights, b, c, m, k, n, preQuantizedInput);
                return;
            case QuantizationType.IQ2_XXS:
            case QuantizationType.IQ2_XS:
            case QuantizationType.IQ2_S:
            case QuantizationType.IQ3_XXS:
            case QuantizationType.IQ3_S:
            case QuantizationType.IQ1_M:
            case QuantizationType.IQ1_S:
                MatMul.GemmIQCodebook(qt, (byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                return;
            case QuantizationType.Q4_K:
                if (pool is not null)
                    MatMul.GemmQ4_K((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                else
                    MatMul.GemmQ4_K((byte*)weights, b, c, m, k, n, preQuantizedInput);
                return;
            case QuantizationType.Q5_K:
                if (pool is not null)
                    MatMul.GemmQ5_K((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                else
                    MatMul.GemmQ5_K((byte*)weights, b, c, m, k, n, preQuantizedInput);
                return;
            case QuantizationType.Q6_K:
                if (pool is not null)
                    MatMul.GemmQ6_K((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                else
                    MatMul.GemmQ6_K((byte*)weights, b, c, m, k, n, preQuantizedInput);
                return;
            case QuantizationType.NVFP4:
                // NVFP4 x Q8_0 dot (llama.cpp ggml_vec_dot_nvfp4_q8_0); per-column activation quantisation, so batch-invariant.
                // The per-expert second-level scale is applied by the caller.
                MatMul.GemmNvfp4((byte*)weights, b, c, m, k, n, pool, preQuantizedInput);
                return;
            case QuantizationType.MXFP4:
                // SIMD pshufb row dot against the F32 activations (no activation quantisation, same maths as the dequant fallback),
                // batch-invariant by construction (see GemmMxfp4). The generic dequant fallback below was ~3 s/token on MiMo-V2 (#935).
                MatMul.GemmMxfp4((byte*)weights, b, c, m, k, n, pool);
                return;
            default:
                // Fallback for quant types without a direct kernel (Q4_0/Q4_1/Q5_1, IQ*, BF16).
                //
                // The packed legacy-quant dots added in #489 are deliberately NOT wired in here,
                // even though this is a GEMM over the same formats. MatMul.GemmLegacyQuantOrDequant
                // chooses its kernel from n, and this is grouped-GEMM MoE: n is the size of an
                // expert's token bucket, which depends on routing. A token's result would then
                // depend on which other tokens happened to route to the same expert in the same
                // forward, and the two kernels do not agree bit for bit (the packed one quantizes
                // the activations). That showed up as SyntheticGemma4GgufRegionAwareLoraTests
                // failing: its expert-down bank is Q5_1, and a region-scoped LoRA delta changed
                // routing enough to move one bucket across the threshold, shifting the logits of
                // tokens in the *other* region by ~3e-3 and breaking the isolation assertion.
                // Making MoE experts use the packed dot needs a batch-invariant policy (always
                // packed, at a prefill cost), which is its own measurement.
                // Dequant per row then F32 dot, row-parallel and dequantizing each row once for
                // all n columns (#263). Shares MatMul.GemmDequantRows with the model's own
                // fallback so both stay bit-identical.
                MatMul.GemmDequantRows((byte*)weights, qt, b, c, m, k, n, pool);
                return;
        }
    }

    /// <summary>
    /// GroupedGEMM MoE core: routes once (via <see cref="Route"/>), buckets tokens per expert,
    /// then dispatches to <see cref="ExecuteRoutedFromAssignments"/> using a per-expert F32
    /// pointer array (the public <c>Execute</c> / <c>ExecuteWithSharedExpert</c> entry points
    /// always pass discontiguous F32 expert weights). Bit-identical to the historical
    /// scalar/grouped kernel.
    /// </summary>
    [SkipLocalsInit]
    private static void ExecuteCoreGrouped(
        ReadOnlySpan<float> hidden,
        ReadOnlySpan<float> gateWeights,
        ReadOnlySpan<nint> expertsW1,
        ReadOnlySpan<nint> expertsW2,
        ReadOnlySpan<nint> expertsW3,
        Span<float> output,
        int numExperts,
        int numExpertsPerTok,
        int hiddenSize,
        int intermediateSize,
        int seqLen,
        bool normTopKProb,
        ReadOnlySpan<nint> sharedGateProj,
        ReadOnlySpan<nint> sharedUpProj,
        ReadOnlySpan<nint> sharedDownProj,
        int sharedIntermediateSize,
        ReadOnlySpan<float> sharedExpertGate,
        ILoraAdapter? loraAdapter,
        int loraLayer,
        bool useGeGLU = false,
        bool routerLora = false,
        bool sharedLora = false)
    {
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        if (numExpertsPerTok <= 0 || numExpertsPerTok > numExperts)
            throw new ArgumentOutOfRangeException(nameof(numExpertsPerTok));
        if (hidden.Length < (long)seqLen * hiddenSize)
            throw new ArgumentException("hidden too small", nameof(hidden));
        if (output.Length < (long)seqLen * hiddenSize)
            throw new ArgumentException("output too small", nameof(output));
        if (gateWeights.Length < (long)numExperts * hiddenSize)
            throw new ArgumentException("gateWeights too small", nameof(gateWeights));
        if (expertsW1.Length != numExperts || expertsW2.Length != numExperts || expertsW3.Length != numExperts)
            throw new ArgumentException("Expert weight arrays must each have numExperts entries.");

        if (seqLen == 0) return;

        int totalAssignments = seqLen * numExpertsPerTok;

        // Phase 1: routing + bucketing — small scratch arrays rented per call.
        int[] assignExpertBuf = ArrayPool<int>.Shared.Rent(totalAssignments);
        float[] assignWeightBuf = ArrayPool<float>.Shared.Rent(totalAssignments);
        int[] bucketCursorsBuf = ArrayPool<int>.Shared.Rent(numExperts + 1);
        int[] bucketTokensBuf = ArrayPool<int>.Shared.Rent(totalAssignments);
        int[] bucketSlotsBuf = ArrayPool<int>.Shared.Rent(totalAssignments);
        int[] uniqueExpertsBuf = ArrayPool<int>.Shared.Rent(Math.Min(numExperts, totalAssignments));

        try
        {
            int uniqueCount = Route(
                hidden, gateWeights,
                assignExpertBuf.AsSpan(0, totalAssignments),
                assignWeightBuf.AsSpan(0, totalAssignments),
                bucketCursorsBuf.AsSpan(0, numExperts + 1),
                bucketTokensBuf.AsSpan(0, totalAssignments),
                bucketSlotsBuf.AsSpan(0, totalAssignments),
                uniqueExpertsBuf.AsSpan(),
                numExperts, numExpertsPerTok, hiddenSize, seqLen,
                normTopKProb,
                loraAdapter: loraAdapter, loraLayer: loraLayer, routerLora: routerLora);

            // Phase 2: per-expert SwiGLU + accumulation. F32 per-expert pointer array
            // is passed via the F32 override params; the strided base is unused for F32.
            ExecuteRoutedFromAssignments(
                hidden,
                gateExpsRawBase: 0, QuantizationType.F32, gateExpsRowBytes: 0, expertsW1,
                upExpsRawBase: 0, QuantizationType.F32, upExpsRowBytes: 0, expertsW3,
                downExpsRawBase: 0, QuantizationType.F32, downExpsRowBytes: 0, expertsW2,
                assignExpertBuf.AsSpan(0, totalAssignments),
                assignWeightBuf.AsSpan(0, totalAssignments),
                bucketCursorsBuf.AsSpan(0, numExperts + 1),
                bucketTokensBuf.AsSpan(0, totalAssignments),
                bucketSlotsBuf.AsSpan(0, totalAssignments),
                uniqueExpertsBuf.AsSpan(0, Math.Min(uniqueCount, uniqueExpertsBuf.Length)),
                uniqueCount,
                output,
                numExperts, numExpertsPerTok, hiddenSize, intermediateSize, seqLen,
                sharedGateProj, sharedUpProj, sharedDownProj,
                sharedIntermediateSize, sharedExpertGate,
                loraAdapter, loraLayer,
                threadPool: null,
                useGeGLU,
                sharedLora: sharedLora);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(assignExpertBuf);
            ArrayPool<float>.Shared.Return(assignWeightBuf);
            ArrayPool<int>.Shared.Return(bucketCursorsBuf);
            ArrayPool<int>.Shared.Return(bucketTokensBuf);
            ArrayPool<int>.Shared.Return(bucketSlotsBuf);
            ArrayPool<int>.Shared.Return(uniqueExpertsBuf);
        }
    }

    /// <summary>Adapter site names of the single shared expert (HF module names), applied when <c>sharedLora</c> is set (#2121).</summary>
    internal const string RouterSite = "mlp.gate", SharedExpertGateVectorSite = "mlp.shared_expert_gate";

    /// <summary>Several shared experts (DeepSeek style, #2143): ONE fused site per projection of width n*sI (gate/up output rows, down input columns), expert k owning slice [k*sI,(k+1)*sI).</summary>
    internal const string SharedExpertsGateSite = "mlp.shared_experts.gate_proj", SharedExpertsUpSite = "mlp.shared_experts.up_proj", SharedExpertsDownSite = "mlp.shared_experts.down_proj";

    internal const string SharedGateSite = "mlp.shared_expert.gate_proj", SharedUpSite = "mlp.shared_expert.up_proj", SharedDownSite = "mlp.shared_expert.down_proj";

    private static string ExpertProjectionName(int expert, string projection)
        => $"mlp.experts.{expert}.{projection}";

    /// <summary>
    /// The delta of a FUSED projection restricted to output rows [<paramref name="sliceOffset"/>, +<paramref name="sliceWidth"/>): y[t, :sliceWidth] += scale * A[slice rows] (B x[t]).
    /// <paramref name="fusedOutputDim"/> is the adapter factor's full output width; the A factor is [outputDim, rank] row-major, so a slice of output rows is a contiguous sub-block of A.
    /// </summary>
    internal static void ApplyLoraDeltaOutputSlice(
        ILoraAdapter? adapter, int layer, string projection,
        float* input, float* output, int seqLen, int inputDim, int fusedOutputDim, int sliceOffset, int sliceWidth)
    {
        if (adapter is null || layer < 0) return;
        if (adapter.GetLayerWeights(layer, projection) is not { } w) return;
        if (w.InputDim != inputDim || w.OutputDim != fusedOutputDim)
            throw new InvalidOperationException(
                $"LoRA adapter '{adapter.Name}' layer={layer} proj='{projection}' shape ({w.InputDim}x{w.OutputDim}) does not match the fused shared-experts projection ({inputDim}x{fusedOutputDim}).");
        var aDType = w.ResolvedAWeightDType;
        int aElemBytes = aDType == LoraWeightDType.F32 ? 4 : 2;
        byte* aSlice = (byte*)w.AHandle + (long)sliceOffset * adapter.Rank * aElemBytes;
        LoraDelta.Apply(input, (void*)w.BHandle, aSlice, output, seqLen, inputDim, sliceWidth, adapter.Rank, adapter.Alpha / adapter.Rank,
            w.WeightDType, aDType, 0);
    }

    /// <summary>
    /// The delta of a FUSED projection restricted to INPUT columns [<paramref name="sliceOffset"/>, +<paramref name="sliceWidth"/>) (#2143, the down factor of several shared experts): y += scale * A (B[:, slice] x).
    /// The B factor is <c>[rank, fusedInputDim]</c> row-major, so a column slice is not contiguous: the block is dequantised and copied into a transient <c>[rank, sliceWidth]</c> F32 buffer
    /// (rank x sliceWidth floats, independent of the sequence length; no activation buffer is concatenated).
    /// </summary>
    internal static void ApplyLoraDeltaInputSlice(
        ILoraAdapter? adapter, int layer, string projection,
        float* input, float* output, int seqLen, int fusedInputDim, int sliceOffset, int sliceWidth, int outputDim)
    {
        if (adapter is null || layer < 0) return;
        if (adapter.GetLayerWeights(layer, projection) is not { } w) return;
        if (w.InputDim != fusedInputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException(
                $"LoRA adapter '{adapter.Name}' layer={layer} proj='{projection}' shape ({w.InputDim}x{w.OutputDim}) does not match the fused shared-experts projection ({fusedInputDim}x{outputDim}).");
        int rank = adapter.Rank;
        float[] full = ArrayPool<float>.Shared.Rent(rank * fusedInputDim), block = ArrayPool<float>.Shared.Rent(rank * sliceWidth);
        try
        {
            LoraDelta.DequantRowsToF32((void*)w.BHandle, w.WeightDType, full, rank, fusedInputDim);
            for (int r = 0; r < rank; r++)
                Array.Copy(full, (long)r * fusedInputDim + sliceOffset, block, (long)r * sliceWidth, sliceWidth);
            fixed (float* bp = block)
                LoraDelta.Apply(input, bp, (void*)w.AHandle, output, seqLen, sliceWidth, outputDim, rank, adapter.Alpha / adapter.Rank,
                    LoraWeightDType.F32, w.ResolvedAWeightDType, 0);
        }
        finally { ArrayPool<float>.Shared.Return(full); ArrayPool<float>.Shared.Return(block); }
    }

    internal static void ApplyLoraDelta(
        ILoraAdapter? adapter,
        int layer,
        string projection,
        float* input,
        float* output,
        int seqLen,
        int inputDim,
        int outputDim)
    {
        if (adapter is null || layer < 0) return;
        var lora = adapter.GetLayerWeights(layer, projection);
        if (lora is not { } w) return;
        if (w.InputDim != inputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException(
                $"LoRA adapter '{adapter.Name}' layer={layer} proj='{projection}' shape "
                + $"({w.InputDim}x{w.OutputDim}) does not match MoE projection "
                + $"({inputDim}x{outputDim}).");

        float scale = adapter.ScaleFor(in w);
        int rank = adapter.RankFor(in w);   // this site's own rank (#2172)
        // Phase 4d.6 — opt into the outer-product stage-2 fast path when
        // available (rank=16 + AVX-512). EnsureATransposedF32 caches the
        // transposed-A on the adapter so subsequent calls hit the fast path
        // with no extra work; per-expert MoE projections each get their own
        // cached buffer, indexed by the synthetic projection name.
        nint aTransposedHandle = LoraStage2.EnsureATransposedF32(
            LoraAdapter.AsConcrete(adapter), layer, projection, in w, rank);
        LoraDelta.Apply(input, (void*)w.BHandle, (void*)w.AHandle, output,
            seqLen, inputDim, outputDim, rank, scale,
            w.WeightDType, w.WeightDType, aTransposedHandle);
    }

    /// <summary>
    /// Per-token final accumulation: walks slots 0..k-1 in order and
    /// (optionally) applies the shared-expert contribution, matching the
    /// scalar kernel's accumulation sequence exactly for bit-identity.
    /// </summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinalAccumulate(
        float* scatterDownPtr,
        float* sharedDownPtr,
        float[]? sharedScale,
        ReadOnlySpan<float> assignWeight,
        float* outPtr,
        Span<float> acc,
        int seqLen,
        int numExpertsPerTok,
        int hiddenSize,
        bool hasShared)
    {
        for (int t = 0; t < seqLen; t++)
        {
            acc.Clear();
            for (int slot = 0; slot < numExpertsPerTok; slot++)
            {
                int assignIdx = t * numExpertsPerTok + slot;
                float w = assignWeight[assignIdx];
                if (w == 0f) continue;

                var downRow = new ReadOnlySpan<float>(
                    scatterDownPtr + (long)assignIdx * hiddenSize, hiddenSize);
                TensorPrimitives.MultiplyAdd(downRow, w, acc, acc);
            }

            if (hasShared)
            {
                float scale = sharedScale![t];
                var sdRow = new ReadOnlySpan<float>(
                    sharedDownPtr + (long)t * hiddenSize, hiddenSize);
                TensorPrimitives.MultiplyAdd(sdRow, scale, acc, acc);
            }

            acc.CopyTo(new Span<float>(outPtr + (long)t * hiddenSize, hiddenSize));
        }
    }

    /// <summary>
    /// Clover's block expert coreset (DiffuSpace <c>modeling_clover_moe.coreset_torch</c>, #1828): restricts every row of a preview block
    /// to one shared expert subset, in place on the router logits <c>[rows, numExperts]</c>, before the ordinary softmax + top-k.
    /// </summary>
    /// <remarks>
    /// Per row: the top-<paramref name="topK"/> experts by logit (stable: lower index first on ties) and their full-softmax probabilities
    /// are summed into a per-expert mass. The masses are normalised and sorted descending (stable), and an expert is kept while the mass
    /// strictly before it is below <paramref name="topP"/> (the first is always kept). Every other expert's logit is set to <c>-inf</c> in
    /// every row. When fewer than <paramref name="topK"/> experts survive, the top-k that follows fills the remaining slots with
    /// zero-probability experts, which contribute nothing, as in HF (whose argsort also returns <c>-inf</c> entries there). The float
    /// operation order follows HF (row-major scatter-add, then <c>cumsum - p</c>). Scratch: <c>numExperts</c> floats, ints and bools plus
    /// the per-row top-k, on the stack up to 256 experts.
    /// </remarks>
    [SkipLocalsInit]
    public static void ApplyBlockCoreset(Span<float> logits, int rows, int numExperts, int topK, float topP)
    {
        if (rows <= 0) return;
        if (numExperts <= 0 || topK <= 0 || topK > numExperts) throw new ArgumentOutOfRangeException(nameof(topK));
        if (!(topP > 0f && topP <= 1f)) throw new ArgumentOutOfRangeException(nameof(topP), "The coreset top_p must be in (0, 1].");
        if (logits.Length < rows * numExperts) throw new ArgumentException("logits too small", nameof(logits));

        bool small = numExperts <= 256;
        float[]? rentedF = small ? null : ArrayPool<float>.Shared.Rent(numExperts);
        int[]? rentedI = small ? null : ArrayPool<int>.Shared.Rent(numExperts);
        Span<float> totals = small ? stackalloc float[numExperts] : rentedF.AsSpan(0, numExperts);
        Span<int> order = small ? stackalloc int[numExperts] : rentedI.AsSpan(0, numExperts);
        Span<bool> keep = small ? stackalloc bool[numExperts] : new bool[numExperts];
        Span<int> topIdx = stackalloc int[topK];
        Span<float> topVal = stackalloc float[topK];
        try
        {
            totals.Clear();
            for (int r = 0; r < rows; r++)
            {
                var row = logits.Slice(r * numExperts, numExperts);
                float max = float.NegativeInfinity;
                for (int e = 0; e < numExperts; e++) max = MathF.Max(max, row[e]);
                float sum = 0f;
                for (int e = 0; e < numExperts; e++) sum += MathF.Exp(row[e] - max);
                SelectTopK(row, topIdx, topVal);
                for (int s = 0; s < topK; s++)
                    totals[topIdx[s]] += MathF.Exp(topVal[s] - max) / sum;
            }

            float total = 0f;
            for (int e = 0; e < numExperts; e++) total += totals[e];
            float denom = MathF.Max(total, 1e-9f);
            for (int e = 0; e < numExperts; e++) { totals[e] /= denom; order[e] = e; }

            // Stable descending insertion sort by mass (numExperts is small: 8..256).
            for (int i = 1; i < numExperts; i++)
            {
                int cur = order[i];
                float v = totals[cur];
                int j = i - 1;
                while (j >= 0 && totals[order[j]] < v) { order[j + 1] = order[j]; j--; }
                order[j + 1] = cur;
            }

            float cum = 0f;
            for (int i = 0; i < numExperts; i++)
            {
                float p = totals[order[i]];
                cum += p;
                keep[order[i]] = i == 0 || (cum - p) < topP;
            }
            for (int r = 0; r < rows; r++)
            {
                var row = logits.Slice(r * numExperts, numExperts);
                for (int e = 0; e < numExperts; e++)
                    if (!keep[e]) row[e] = float.NegativeInfinity;
            }
        }
        finally
        {
            if (rentedF is not null) ArrayPool<float>.Shared.Return(rentedF);
            if (rentedI is not null) ArrayPool<int>.Shared.Return(rentedI);
        }
    }

    /// <summary>
    /// Selects the top-k largest entries of <paramref name="probs"/> in
    /// descending order. Writes indices and probabilities into
    /// <paramref name="topkIdx"/> / <paramref name="topkProb"/>.
    /// Stable on ties: the lower original index wins, matching <c>torch.topk</c>'s
    /// forward-order CPU behaviour.
    /// </summary>
    [SkipLocalsInit]
    internal static void SelectTopK(
        ReadOnlySpan<float> probs, Span<int> topkIdx, Span<float> topkProb)
    {
        int k = topkIdx.Length;
        int n = probs.Length;

        // Repeated max-scan with masking by "already picked". For small k and
        // n (Mixtral-style 8..64 experts with k=2..4) this is faster and
        // allocation-free vs sorting.
        for (int slot = 0; slot < k; slot++)
        {
            int bestIdx = -1;
            float bestVal = float.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                // Skip indices already claimed — linear scan over k is fine.
                bool claimed = false;
                for (int p = 0; p < slot; p++)
                    if (topkIdx[p] == i) { claimed = true; break; }
                if (claimed) continue;

                float v = probs[i];
                // Strict > ensures lower index wins on ties (stable).
                if (v > bestVal)
                {
                    bestVal = v;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0)
            {
                // Nothing beat -inf: every unclaimed score is NaN or -inf (#2543). Selection stays total: take the lowest
                // unclaimed index and hand back its own (non-finite) score, so the result is in range and the NaN still
                // reaches the logits, where the non-finite refusal fires. Unreachable for finite scores.
                bestIdx = LowestUnclaimed(topkIdx.Slice(0, slot), n);
                if (bestIdx >= 0) bestVal = probs[bestIdx];
            }
            topkIdx[slot] = bestIdx;
            topkProb[slot] = bestVal;
        }
    }

    /// <summary>
    /// The lowest index in <c>[0, n)</c> that is not in <paramref name="claimed"/>, or -1 when all are claimed. The total
    /// fallback of every top-k router selection when no remaining score compares greater than -inf (all NaN or -inf, #2543).
    /// </summary>
    public static int LowestUnclaimed(ReadOnlySpan<int> claimed, int n)
    {
        for (int i = 0; i < n; i++)
        {
            bool used = false;
            for (int p = 0; p < claimed.Length; p++)
                if (claimed[p] == i) { used = true; break; }
            if (!used) return i;
        }
        return -1;
    }
}
