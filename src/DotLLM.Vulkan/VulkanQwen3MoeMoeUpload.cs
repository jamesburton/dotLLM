using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan;

/// <summary>
/// Per-layer streaming uploader for Qwen3MoeHybrid routed MoE banks. At
/// Qwen3.6-35B-A3B scale (256 experts × 40 layers × 3 matrices × ~1M elems)
/// a fully-resident F32 routed-expert layout would consume ~120 GB of device
/// memory; we instead keep weights HOST-side as raw quant views inside
/// <see cref="MoeLayerWeights"/> and dequantise+upload one layer's banks
/// right before each MoE dispatch.
/// </summary>
/// <remarks>
/// <para>
/// The returned <see cref="LayerBundle"/> is <see cref="IDisposable"/>. The
/// model's default policy is to dispose after each forward (streaming mode);
/// opt into per-layer resident caching with
/// <c>DOTLLM_VK_MOE_RESIDENT=1</c>, in which case the bundle survives for
/// the lifetime of the model.
/// </para>
/// <para>
/// <b>Resident-quant overlay (Q6_K, Q4_K, Q5_K), per bank.</b> When the
/// caller asks for a resident-quant upload (<c>residentQuant: true</c>),
/// EACH of the three routed banks (gate/up/down, i.e. W1/W3/W2)
/// independently resolves to raw-quant-resident storage if its own source
/// quant is one of <see cref="s_ResidentQuantTypes"/> — there is no
/// requirement that all three banks share one quant type. Resident bytes are
/// block-sized per <c>Dequantize.RowByteSize</c>, layout matching the
/// corresponding <c>DotLLM.Cpu.Kernels.Dequantize*</c> scalar reference, so a
/// matching device-side indexed matmul kernel
/// (<see cref="DotLLM.Vulkan.Kernels.MoeIndexedMatmulQ6_KF32Kernel"/>,
/// <see cref="DotLLM.Vulkan.Kernels.MoeIndexedMatmulQ4_KF32Kernel"/>, or
/// <see cref="DotLLM.Vulkan.Kernels.MoeIndexedMatmulQ5_KF32Kernel"/>) can
/// dequantise per row. This is what lets multi-GB routed banks (e.g.
/// Qwen3.6-A3B-Q6_K_XL: ~25 GB Q6_K vs ~120 GB F32; UD-Q4_K_XL: gate/up
/// Q4_K + down Q5_K, per-bank resident since #372) fit on Strix Halo's
/// 128 GB unified memory while still resident across forwards. A bank falls
/// back to F32 dequant, independently of its sibling banks, when its own
/// source isn't one of the supported quant types — the F32 indexed kernel
/// is the historical correctness-first path and remains the streaming
/// default.
/// </para>
/// </remarks>
internal static class VulkanQwen3MoeMoeUpload
{
    /// <summary>
    /// Quant types with a resident (raw-block, on-device-dequant) indexed
    /// matmul kernel wired into <see cref="VulkanQwen3MoeHybridTransformerModel.RecordIndexedMoeMatmul"/>.
    /// Adding a new entry here requires: (1) a kernel following the
    /// <c>MoeIndexedMatmulQ6_KF32Kernel</c> pattern, (2) wiring it into
    /// <see cref="VulkanQwen3MoeHybridKernels"/>, and (3) a dispatch arm in
    /// <c>RecordIndexedMoeMatmul</c>.
    /// </summary>
    private static readonly HashSet<QuantizationType> s_ResidentQuantTypes = new()
    {
        QuantizationType.Q6_K,
        QuantizationType.Q4_K,
        QuantizationType.Q5_K,
        // #849: legacy 32-element-block banks (UD-Q4_K_XL down projections are Q5_1, Q8_0 in a few layers). Indexed F32 kernels,
        // MMVQ decode kernels and grouped coopmat prefill kernels exist for both; they need K % 32 == 0 (always true for real models).
        QuantizationType.Q5_1,
        QuantizationType.Q8_0,
        // #823: IQ-family banks (UD-IQ4_XS: IQ3_S gate/up, IQ4_XS gate/up in a layer, IQ4_NL down). Served by the indexed IQ MMVQ decode
        // kernels (MoeIndexedMatmulIqMmvqKernel, which needs integer-dot-product) and nothing else: there is no scalar F32-in indexed
        // kernel for them, so BankStaysPacked refuses them on a device without dp4a and they widen to F32 as before.
        QuantizationType.IQ3_S,
        QuantizationType.IQ4_XS,
        QuantizationType.IQ4_NL,
        QuantizationType.IQ2_XXS,
        QuantizationType.IQ2_XS,
        QuantizationType.IQ2_S,
        QuantizationType.IQ3_XXS,
        QuantizationType.Q2_0,
        QuantizationType.IQ1_M,
        // #1018: Q4_0 banks (LFM2.5-24B-A2B) stay packed: indexed MMVQ decode + grouped coopmat prefill, same 18-byte block as IQ4_NL.
        QuantizationType.Q4_0,
        // Edge0 G3 (#1981): Q3_K banks (Edge0 gate/up experts, K = 1792 = 7 super-blocks) stay packed: indexed MMVQ decode + grouped coopmat prefill
        // (MoeIqQuant.Q3_K). Needs K % 256 == 0 like every super-block IQ format (BankStaysPacked checks it through MoeIqFormats).
        QuantizationType.Q3_K,
    };

    /// <summary>
    /// True when a routed bank of source quant <paramref name="qt"/> and input width <paramref name="kDim"/> stays packed on the device
    /// (the single source of truth shared with the pre-load residency estimate, so the two cannot drift).
    /// </summary>
    internal static bool BankStaysPacked(QuantizationType qt, int kDim, bool integerDot = true)
        => s_ResidentQuantTypes.Contains(qt)
            && (qt is not (QuantizationType.Q5_1 or QuantizationType.Q8_0) || kDim % 32 == 0)
            && (qt != QuantizationType.Q4_0 || Q4_0NativeEnabled)
            && (DotLLM.Vulkan.Kernels.MoeIqFormats.FromQuantizationType(qt) is not { } iq || (kDim % DotLLM.Vulkan.Kernels.MoeIqFormats.Describe(iq).GroupSize == 0 && integerDot && IqBanksResidentEnabled));

    /// <summary>#1018 A/B switch: <c>DOTLLM_VK_Q4_0_NATIVE=0</c> disables every native Q4_0 Vulkan kernel (dense and routed banks): Q4_0 expert banks widen to
    /// F32 as before and the LFM2 loader falls back to its exact Q4_0 -> Q8_0 transcode.</summary>
    internal static bool Q4_0NativeEnabled => Environment.GetEnvironmentVariable("DOTLLM_VK_Q4_0_NATIVE") != "0";

    /// <summary>#823 A/B switch: <c>DOTLLM_VK_IQ_RESIDENT=0</c> widens IQ expert banks to F32 as before (pairs with the residency estimate).</summary>
    internal static bool IqBanksResidentEnabled => Environment.GetEnvironmentVariable("DOTLLM_VK_IQ_RESIDENT") != "0"
        && Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_MMVQ") != "0";   // the MMVQ kernels are what read these banks

    /// <summary>
    /// Resolves the on-device storage type for ONE routed bank, independent
    /// of its sibling banks: raw-quant-resident when <paramref name="residentQuant"/>
    /// is requested, a raw view is available, and the source quant is in
    /// <see cref="s_ResidentQuantTypes"/>; F32 dequant otherwise.
    /// </summary>
    private static QuantizationType ResolveBankQuantType(
        QuantizationType sourceQt, bool residentQuant, bool hasRawQuantView, int kDim, bool integerDot = true)
        => residentQuant && hasRawQuantView && BankStaysPacked(sourceQt, kDim, integerDot)
            ? sourceQt
            : QuantizationType.F32;

    /// <summary>
    /// One layer's worth of device-resident MoE weights: router gate, three
    /// routed-expert banks (F32, Q6_K-resident, or Q4_K-resident), optional
    /// shared-expert projections, optional Qwen1.5-MoE sigmoid gate.
    /// </summary>
    public sealed class LayerBundle : IDisposable
    {
        private readonly VulkanDevice.Buffer _gate;
        /// <summary>Router weights <c>[experts, hidden]</c>; the type is <see cref="GateQuantType"/>. A diagnostic runtime selector (<see cref="RouterSelect"/>) can swap in a side-by-side candidate.</summary>
        public VulkanDevice.Buffer Gate => RouterSelect != 0 && GateAlt is { } alt && alt.TryGetValue(RouterSelect == 5 ? 2 : RouterSelect, out var b) ? b : _gate;
        /// <summary>Device storage type of <see cref="Gate"/> (#2239 / #1107 rule 1): F32 by default for a resident host-F32 router, Q8_0 / F16 / BF16 / F32 via <c>DOTLLM_VK_MOE_ROUTER</c>; BF16 for an Edge0 router.</summary>
        public QuantizationType GateQuantType
        {
            get
            {
                if (RouterSelect != 0 && GateAlt is not null)
                    return RouterSelect switch { 1 => QuantizationType.F32, 2 or 5 => QuantizationType.Q8_0, 3 => QuantizationType.F16, 4 => QuantizationType.BF16, _ => DefaultGateQt };
                return DefaultGateQt;
            }
        }
        internal QuantizationType DefaultGateQt { get; init; } = QuantizationType.F32;
        /// <summary>Diagnostic side-by-side router copies keyed by selector code (1 F32, 2 Q8_0, 3 F16, 4 BF16); only with <c>DOTLLM_VK_MOE_ROUTER_ALL=1</c>.</summary>
        public Dictionary<int, VulkanDevice.Buffer>? GateAlt { get; init; }
        /// <summary>Diagnostic runtime selector: 0 = the uploaded default, 1 F32, 2 Q8_0 (Q8_1 activations: the pre-contract path, kept as a control), 3 F16, 4 BF16, 5 Q8_0 with F32 activations (what the q8_0 opt-in does). Needs <c>DOTLLM_VK_MOE_ROUTER_ALL=1</c> at load for non-zero.</summary>
        internal static int RouterSelect { get; set; }
        /// <summary>
        /// Routed-expert W1 (gate) bank. Layout depends on <see cref="W1QuantType"/>:
        /// <list type="bullet">
        ///   <item><c>F32</c>: <c>[numExperts, intermediate, hidden]</c> contiguous floats.</item>
        ///   <item><c>Q6_K</c>: <c>[numExperts, intermediate, (hidden/256)*210]</c> raw block bytes.</item>
        ///   <item><c>Q4_K</c>: <c>[numExperts, intermediate, (hidden/256)*144]</c> raw block bytes.</item>
        ///   <item><c>Q5_K</c>: <c>[numExperts, intermediate, (hidden/256)*176]</c> raw block bytes.</item>
        /// </list>
        /// </summary>
        public VulkanDevice.Buffer W1Bank { get; }
        /// <summary>Routed-expert W2 (down) bank. See <see cref="W1Bank"/>; the M/K dims swap (M=hidden, K=intermediate).</summary>
        public VulkanDevice.Buffer W2Bank { get; }
        /// <summary>Routed-expert W3 (up) bank. See <see cref="W1Bank"/>.</summary>
        public VulkanDevice.Buffer W3Bank { get; }

        /// <summary>
        /// Storage type of <see cref="W1Bank"/> (gate) — <see cref="QuantizationType.F32"/>
        /// (dequantised floats) or one of <see cref="s_ResidentQuantTypes"/> (resident raw
        /// blocks). Resolved independently per bank (#372) — see <see cref="ResolveBankQuantType"/>.
        /// The Vulkan model's <c>RecordIndexedMoeMatmul</c> dispatches the matching indexed
        /// kernel per bank based on these fields.
        /// </summary>
        public QuantizationType W1QuantType { get; }
        /// <summary>Storage type of <see cref="W2Bank"/> (down). See <see cref="W1QuantType"/>.</summary>
        public QuantizationType W2QuantType { get; }
        /// <summary>Storage type of <see cref="W3Bank"/> (up). See <see cref="W1QuantType"/>.</summary>
        public QuantizationType W3QuantType { get; }

        public int NumExperts { get; }

        /// <summary>
        /// Expert slots per layer when the routed banks are TIERED (#939): <see cref="W1Bank"/> / <see cref="W2Bank"/> / <see cref="W3Bank"/> then hold only this many
        /// experts (slot-indexed) and <see cref="Tier"/> keeps them filled. 0 = the banks hold all <see cref="NumExperts"/> experts (resident, the default).
        /// </summary>
        public int SlotCount { get; init; }

        /// <summary>Experts the bank buffers hold: what the indexed expert kernels take as their <c>numExperts</c> bound (the router still scores <see cref="NumExperts"/>).</summary>
        public int BankExperts => SlotCount > 0 ? SlotCount : NumExperts;

        /// <summary>Tiering host step (null = resident: the recorded command stream is exactly the untiered one).</summary>
        internal Tiering.VulkanExpertTier? Tier { get; private set; }

        /// <summary>Layer index this bundle has inside <see cref="Tier"/>.</summary>
        internal int TierLayer { get; private set; }

        /// <summary>Connects the bundle to the tier that fills its slots.</summary>
        internal void AttachTier(Tiering.VulkanExpertTier tier, int layer) { Tier = tier; TierLayer = layer; }

        public int NumExpertsPerTok { get; }
        public int IntermediateSize { get; }
        public bool NormTopKProb { get; }

        public bool HasSharedExpert { get; }
        public int NumSharedExperts { get; }
        public int SharedIntermediateSize { get; }
        // Shared expert convention: Qwen3MoeHybrid carries one shared expert per
        // layer, so we fuse the per-shared-expert weights into single banks here.
        // (DeepSeek-V2/V3 can have N>1 shared experts; the qwen35moe production
        // path is N==1 with the sigmoid-gated convention.)
        public VulkanDevice.Buffer? SharedGate { get; }
        public VulkanDevice.Buffer? SharedUp { get; }
        public VulkanDevice.Buffer? SharedDown { get; }
        public VulkanDevice.Buffer? SharedExpertGate { get; }   // Qwen1.5-MoE per-token sigmoid gate
        /// <summary>Storage type of <see cref="SharedGate"/> / <see cref="SharedUp"/> / <see cref="SharedDown"/>: F16 by default (half the decode
        /// bytes of F32, and the F16 GEMV / coopmat paths), F32 with <c>DOTLLM_VK_MOE_SHARED_F16=0</c>.</summary>
        public QuantizationType SharedQuantType { get; }

        /// <summary>Edge0 latent-MoE device buffers of this layer (D, U per group, labels, 1/s), or null for an ordinary MoE layer. When set, <see cref="W1Bank"/> /
        /// <see cref="W3Bank"/> / <see cref="W2Bank"/> are the Q3_K / Q3_K / IQ4_NL split banks of the pack and <see cref="Gate"/> is the BF16 router (Edge0 G3, #1981).</summary>
        internal Edge0LayerBuffers? Edge0 { get; init; }

        /// <summary>Edge0 MTP head experts (G6, #1990): the planar Q2_0 blobs of <c>mtp/experts.bin</c>, imported in place. When set, the three banks are this one buffer and the layer is recorded by <c>RecordEdge0MtpMoeLayer</c>.</summary>
        internal Edge0MtpExperts? Edge0Mtp { get; init; }

        /// <summary>Decode-only raw Q8_0 copies of the shared gate / up projections (half the bytes of F16; aliases the mmap'd GGUF pages on UMA, so
        /// no extra residency). Null unless the source tensors are Q8_0 with K % 32 == 0 (<c>DOTLLM_VK_MOE_SHARED_Q8=0</c> disables).</summary>
        public VulkanDevice.Buffer? SharedGateQ8 { get; init; }
        /// <inheritdoc cref="SharedGateQ8"/>
        public VulkanDevice.Buffer? SharedUpQ8 { get; init; }

        /// <summary>Sigmoid (DeepSeek-V3 / GLM / MiMo / LFM2-MoE) routing: top-k picked on sigmoid(logit) + <see cref="SelectionBias"/>, weights are the
        /// UNBIASED sigmoids of the picked experts (renormalised when <see cref="NormTopKProb"/>), then times <see cref="WeightsScale"/> (#1015).</summary>
        public bool SigmoidGating { get; init; }
        /// <summary>Per-expert selection bias (<c>exp_probs_b</c>); non-null iff <see cref="SigmoidGating"/> and the source carries one.</summary>
        public VulkanDevice.Buffer? SelectionBias { get; init; }
        /// <summary>Scale applied to the final top-k weights (<c>expert_weights_scale</c>).</summary>
        public float WeightsScale { get; init; } = 1.0f;

        public LayerBundle(
            VulkanDevice.Buffer gate, VulkanDevice.Buffer w1Bank, VulkanDevice.Buffer w2Bank, VulkanDevice.Buffer w3Bank,
            QuantizationType w1QuantType, QuantizationType w2QuantType, QuantizationType w3QuantType,
            int numExperts, int numExpertsPerTok, int intermediate, bool normTopKProb,
            bool hasShared, int numSharedExperts, int sharedIntermediate,
            VulkanDevice.Buffer? sharedGate, VulkanDevice.Buffer? sharedUp, VulkanDevice.Buffer? sharedDown,
            VulkanDevice.Buffer? sharedExpertGate,
            QuantizationType sharedQuantType = QuantizationType.F32)
        {
            SharedQuantType = sharedQuantType;
            _gate = gate; W1Bank = w1Bank; W2Bank = w2Bank; W3Bank = w3Bank;
            W1QuantType = w1QuantType; W2QuantType = w2QuantType; W3QuantType = w3QuantType;
            NumExperts = numExperts; NumExpertsPerTok = numExpertsPerTok;
            IntermediateSize = intermediate; NormTopKProb = normTopKProb;
            HasSharedExpert = hasShared; NumSharedExperts = numSharedExperts;
            SharedIntermediateSize = sharedIntermediate;
            SharedGate = sharedGate; SharedUp = sharedUp; SharedDown = sharedDown;
            SharedExpertGate = sharedExpertGate;
        }

        public void Dispose()
        {
            _gate.Dispose();
            if (GateAlt is not null) foreach (var b in GateAlt.Values) b.Dispose();
            W1Bank.Dispose();
            if (Edge0 is null && Edge0Mtp is null) { W2Bank.Dispose(); W3Bank.Dispose(); }   // an Edge0 layer's three banks are ONE record / blob buffer
            SharedGate?.Dispose(); SharedUp?.Dispose(); SharedDown?.Dispose();
            if (!ReferenceEquals(SharedGateQ8, SharedGate)) SharedGateQ8?.Dispose();
            if (!ReferenceEquals(SharedUpQ8, SharedUp)) SharedUpQ8?.Dispose();
            SharedExpertGate?.Dispose();
            SelectionBias?.Dispose();
            Edge0?.Dispose();
            Edge0Mtp?.Dispose();
        }
    }

    private static long s_banksTicks;

    /// <summary>Process-wide time in the three routed-bank uploads of <see cref="UploadLayer"/> (allocation take + streamed copy) (#874 diagnostic).</summary>
    public static double BanksMilliseconds => Interlocked.Read(ref s_banksTicks) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    /// <summary>
    /// Uploads the routed banks of every non-null entry of <paramref name="layers"/> resident (raw quant), eagerly and in layer order, through one
    /// multi-threaded staging buffer, with the next layers' banks allocated ahead on background threads (#874). Shared by the Flint loader and the
    /// qwen35moe loader (#1224): a lazy upload inside the first forward made that forward pay a ~19 GiB serial page-in as "prefill".
    /// <c>DOTLLM_VULKAN_PARALLEL_UPLOAD=0</c> restores the serial per-layer staging and <c>DOTLLM_VULKAN_BANK_PREALLOC=0</c> the inline allocation.
    /// </summary>
    /// <param name="device">Target device.</param>
    /// <param name="layers">Per-layer MoE weights; null skips the layer (e.g. a CPU-placed MoE layer).</param>
    /// <param name="hiddenSize">Model hidden size.</param>
    /// <param name="onUploaded">Receives each bundle as soon as it exists, so the caller's cleanup owns it even if a later layer fails.</param>
    /// <param name="expertSlots">#939 tiered slot count; 0 uploads every expert.</param>
    /// <param name="sharedPackedDefault">Forwarded to <see cref="UploadLayer"/>.</param>
    internal static void UploadResidentLayers(
        VulkanDevice device, IReadOnlyList<MoeLayerWeights?> layers, int hiddenSize, Action<int, LayerBundle> onUploaded,
        int expertSlots = 0, bool sharedPackedDefault = true)
    {
        bool parallelUpload = !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_PARALLEL_UPLOAD"), "0", StringComparison.Ordinal);
        using var upStaging = parallelUpload
            ? VulkanStagingBuffer.CreateParallel(device, VulkanStagingBuffer.ParallelSlotBytes, VulkanStagingBuffer.ParallelSlotCount) : null;
        // DOTLLM_VULKAN_BANK_PREALLOC=0 allocates each layer's banks inline instead of ahead on background threads (#874). Off with DirectStorage active (#1994):
        // the banks are then read straight into their own heaps, so allocating them ahead would only waste device memory.
        using var prealloc = parallelUpload && expertSlots == 0 && !VulkanWeightImportPolicy.DirectTierActive(device)
            && !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_BANK_PREALLOC"), "0", StringComparison.Ordinal) ? new VulkanBankPrealloc(device) : null;

        const int AllocAhead = 2;
        long heapBytes = device.DeviceLocalHeapBytes();
        const long AheadMargin = 3L << 30;
        void ScheduleLayer(int il)
        {
            if (prealloc is null || il >= layers.Count || layers[il] is not { } moe) return;
            long[] sizes = BankAllocationSizes(moe, hiddenSize, residentQuant: true, integerDot: device.HasIntegerDotProduct);
            // Near the device-local heap boundary allocation ORDER decides what falls back to the slower heap: allocate those inline.
            if (VulkanBankPrealloc.MayAllocateAhead(heapBytes, LiveDeviceBytes(device), prealloc.PendingBytes, sizes.Sum(), AheadMargin))
                prealloc.Schedule(sizes);
        }
        for (int il = 0; il < AllocAhead; il++) ScheduleLayer(il);
        bool layerTrace = string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_MEM_TRACE"), "1", StringComparison.Ordinal);
        for (int il = 0; il < layers.Count; il++)
        {
            if (layers[il] is { } moe)
            {
                long tl = System.Diagnostics.Stopwatch.GetTimestamp();
                double cw0 = VulkanStagingBuffer.CopyWaitMilliseconds, aw0 = VulkanBankPrealloc.WaitMilliseconds, am0 = VulkanDevice.AllocateMemoryMilliseconds;
                onUploaded(il, UploadLayer(device, moe, hiddenSize, residentQuant: true, upStaging, prealloc, expertSlots, sharedPackedDefault));
                if (layerTrace)
                    Console.Error.WriteLine($"[vulkan-load] layer {il}: {System.Diagnostics.Stopwatch.GetElapsedTime(tl).TotalMilliseconds:F0} ms " +
                        $"(memcpy wait {VulkanStagingBuffer.CopyWaitMilliseconds - cw0:F0}, alloc wait {VulkanBankPrealloc.WaitMilliseconds - aw0:F0}, " +
                        $"vkAllocateMemory thread-ms {VulkanDevice.AllocateMemoryMilliseconds - am0:F0}, live {LiveDeviceBytes(device) >> 20} MiB)");
            }
            ScheduleLayer(il + AllocAhead);
        }
        upStaging?.WaitAll();   // the banks are consumed by compute right after the load: drain every queued copy first
    }

    /// <summary>Bytes this device object has allocated across all heaps (the sum is conservative once allocations fall back to the host heap).</summary>
    internal static long LiveDeviceBytes(VulkanDevice device)
    {
        long sum = 0;
        for (int h = 0; h < 16; h++) sum += device.LiveBytesOnHeap(h);
        return sum;
    }

    /// <summary>
    /// Byte sizes of the three routed-expert banks (gate, down, up) <see cref="UploadLayer"/> will allocate for <paramref name="moe"/>,
    /// in allocation order. Mirrors <c>UploadRoutedBankAnyQuant</c> so a <see cref="VulkanBankPrealloc"/> can allocate them ahead (#874).
    /// </summary>
    public static long[] BankAllocationSizes(MoeLayerWeights moe, int hiddenSize, bool residentQuant, bool integerDot = true)
    {
        int numE = moe.NumExperts;
        int interm = moe.IntermediateSize;
        long w1Elems = (long)interm * hiddenSize;
        long w2Elems = (long)hiddenSize * interm;
        long Size(QuantizationType qt, int mDim, int kDim, long elemsF32)
            => qt == QuantizationType.F32 ? (long)numE * elemsF32 * sizeof(float) : (long)numE * Dequantize.RowByteSize(kDim, qt) * mDim;
        return
        [
            Size(ResolveBankQuantType(moe.GateExpsRawQt, residentQuant, moe.HasRawQuantView, hiddenSize, integerDot), interm, hiddenSize, w1Elems),
            Size(ResolveBankQuantType(moe.DownExpsRawQt, residentQuant, moe.HasRawQuantView, interm, integerDot), hiddenSize, interm, w2Elems),
            Size(ResolveBankQuantType(moe.UpExpsRawQt, residentQuant, moe.HasRawQuantView, hiddenSize, integerDot), interm, hiddenSize, w1Elems),
        ];
    }

    /// <summary>
    /// Device format of a host-F32 router (<c>ffn_gate_inp</c>), #2239 / #1107 rule 1. <c>DOTLLM_MOE_ROUTER</c> (legacy <c>DOTLLM_VK_MOE_ROUTER</c>) = <c>f32</c> (default), <c>q8_0</c> (opt-in), <c>f16</c> or <c>bf16</c>, shared with CPU and CUDA (<see cref="DotLLM.Cpu.Kernels.MoeRouterNarrowing"/>).
    /// Q8_0 needs a hidden size that is a multiple of 32; anything else keeps F32. Accumulation is F32 in every kernel.
    /// </summary>
    internal static QuantizationType ResolveRouterQuantType(int hiddenSize, ReadOnlySpan<float> gate = default) => DotLLM.Cpu.Kernels.MoeRouterNarrowing.Resolve(hiddenSize, gate);   // one decision for CPU, CUDA and Vulkan

    /// <summary>Test / probe override of <see cref="ResolveRouterQuantType"/> (null = environment).</summary>
    internal static QuantizationType? RouterFormatOverride { get => DotLLM.Cpu.Kernels.MoeRouterNarrowing.FormatOverride; set => DotLLM.Cpu.Kernels.MoeRouterNarrowing.FormatOverride = value; }

    /// <summary>Host-quantises the F32 router <c>[experts, hidden]</c> to <paramref name="qt"/> and uploads it.</summary>
    internal static unsafe VulkanDevice.Buffer UploadRouter(VulkanDevice device, VulkanStagingBuffer staging, ReadOnlySpan<float> gate, int numE, int hidden, QuantizationType qt)
    {
        long elems = (long)numE * hidden;
        if (qt == QuantizationType.F32)
        {
            var f32 = device.AllocateDeviceLocal(elems * sizeof(float));
            staging.UploadFloats(gate, f32);
            return f32;
        }
        byte[] packed = qt == QuantizationType.BF16 ? ToBf16(gate, elems) : DotLLM.Cpu.Kernels.Quantize.FromFloat32(gate, elems, qt);
        int pad = (-packed.Length) & 3;
        var buf = device.AllocateDeviceLocal(packed.Length + pad);
        fixed (byte* p = packed) staging.UploadBytes((nint)p, packed.Length, buf, 0, zeroTailBytes: pad);
        return buf;
    }

    private static int s_routerFormatLogged;

    /// <summary>Round-to-nearest-even F32 -> BF16 (little-endian words).</summary>
    internal static byte[] ToBf16(ReadOnlySpan<float> src, long n)
    {
        var dst = new byte[n * 2];
        for (long i = 0; i < n; i++)
        {
            uint b = BitConverter.SingleToUInt32Bits(src[(int)i]);
            ushort h = float.IsNaN(src[(int)i]) ? (ushort)0x7FC0 : (ushort)((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
            dst[2 * i] = (byte)h; dst[2 * i + 1] = (byte)(h >> 8);
        }
        return dst;
    }

    /// <summary>
    /// Uploads one MoE layer's routed banks plus shared-expert weights.
    /// </summary>
    /// <param name="device">Vulkan device.</param>
    /// <param name="moe">CPU-side weight bundle; raw quant view is consulted when present.</param>
    /// <param name="hiddenSize">Hidden dim, needed to size W1/W3 banks.</param>
    /// <param name="residentQuant">
    /// When <c>true</c>, opt into resident-quant upload for each routed bank
    /// whose own source quant is one of <see cref="s_ResidentQuantTypes"/>
    /// (currently Q6_K, Q4_K, Q5_K, Q5_1, Q8_0 — see
    /// <see cref="DotLLM.Vulkan.Kernels.MoeIndexedMatmulQ6_KF32Kernel"/>,
    /// <see cref="DotLLM.Vulkan.Kernels.MoeIndexedMatmulQ4_KF32Kernel"/>, and
    /// <see cref="DotLLM.Vulkan.Kernels.MoeIndexedMatmulQ5_KF32Kernel"/>).
    /// Resolved independently per bank (#372) — gate/up/down do NOT need to
    /// share one quant type, matching llama.cpp "UD" mixed-quant GGUFs whose
    /// down-projection often quantizes differently from gate/up. Resident
    /// bytes are copied without dequantisation, so device memory is ~25 GB
    /// instead of ~120 GB at qwen35moe-A3B-Q6_K_XL scale (Q4_K/Q5_K are
    /// smaller still). A bank whose own source isn't a supported quant type
    /// (or when this flag is <c>false</c>) dequants to F32 — the historical
    /// correctness-first path — independently of its sibling banks. Always
    /// <c>true</c> in resident-MoE mode (the bundle survives across
    /// forwards), <c>false</c> in streaming mode (per-forward F32 upload is
    /// the existing default).
    /// </param>
    /// <param name="sharedStaging">Optional caller-owned (typically multi-threaded) staging buffer reused across layers; null = a per-layer one (#874).</param>
    /// <param name="prealloc">Optional pool of bank buffers allocated ahead on background threads; null = allocate inline (#874).</param>
    /// <param name="expertSlots">Expert tiering (#939): when &gt; 0 the three routed banks are allocated for this many experts and left EMPTY (filled on demand by the tier); 0 = full resident banks.</param>
    /// <param name="sharedPackedDefault">Default for the packed Q8_0 shared-expert upload (#987) when <c>DOTLLM_VK_MOE_SHARED_PACKED</c> is unset: true for the Qwen3.6 hybrid loader and qwen4exp (#2239); the Edge0 path passes false.</param>
    /// <param name="edge0">Edge0 latent-MoE buffers (G3, #1981): the router and the three expert banks come from them instead of <paramref name="moe"/>.</param>
    /// <param name="mtpExperts">Edge0 MTP head experts (G6, #1990): the routed banks are this planar blob buffer (Q2_0); the router and shared expert still come from <paramref name="moe"/>.</param>
    public static unsafe LayerBundle UploadLayer(
        VulkanDevice device, MoeLayerWeights moe, int hiddenSize,
        bool residentQuant = false, VulkanStagingBuffer? sharedStaging = null, VulkanBankPrealloc? prealloc = null, int expertSlots = 0, bool sharedPackedDefault = true,
        Edge0LayerBuffers? edge0 = null, Edge0MtpExperts? mtpExperts = null)
    {
        int numE = moe.NumExperts;
        int interm = moe.IntermediateSize;
        long w1Elems = (long)interm * hiddenSize;
        long w2Elems = (long)hiddenSize * interm;

        // Resolve each bank's storage type independently (#372) — gate/up/down
        // no longer need to share one quant type. Only quant types with a
        // resident indexed-matmul kernel wired up (see s_ResidentQuantTypes)
        // are eligible; anything else falls back to F32 for that bank alone.
        bool integerDot = device.HasIntegerDotProduct;
        QuantizationType w1Qt = mtpExperts is not null ? QuantizationType.Q2_0 : edge0 is not null ? edge0.GateUpType : ResolveBankQuantType(moe.GateExpsRawQt, residentQuant, moe.HasRawQuantView, hiddenSize, integerDot);
        QuantizationType w2Qt = mtpExperts is not null ? QuantizationType.Q2_0 : edge0 is not null ? edge0.DownType : ResolveBankQuantType(moe.DownExpsRawQt, residentQuant, moe.HasRawQuantView, interm, integerDot);
        QuantizationType w3Qt = mtpExperts is not null ? QuantizationType.Q2_0 : edge0 is not null ? edge0.GateUpType : ResolveBankQuantType(moe.UpExpsRawQt, residentQuant, moe.HasRawQuantView, hiddenSize, integerDot);

        // Bounded persistently-mapped staging (issue #147): banks stream through
        // it one expert slab (or chunk) at a time — the previous whole-bank
        // staging write (≈8 GB at qwen35moe-A3B scale at fp32) is gone.
        long maxSlabBytesF32 = Math.Max(w1Elems, w2Elems) * sizeof(float);
        long gateBytes = (long)numE * hiddenSize * sizeof(float);
        long stageBytes = Math.Max(maxSlabBytesF32, gateBytes);
        // #874: a caller-owned staging buffer (one per load, multi-threaded) replaces the per-layer one when its slots are big enough.
        bool useShared = sharedStaging is not null && sharedStaging.Capacity >= Math.Min(stageBytes, VulkanStagingBuffer.MaxChunkBytes / VulkanStagingBuffer.SlotCount);
        using var ownStaging = useShared ? null : VulkanStagingBuffer.Create(device, stageBytes);
        var staging = useShared ? sharedStaging! : ownStaging!;

        // ── Router gate ──────────────────────────────────────────────────────
        VulkanDevice.Buffer gate;
        QuantizationType gateQt;
        Dictionary<int, VulkanDevice.Buffer>? gateAlt = null;
        if (edge0 is not null) { gate = edge0.Router; gateQt = QuantizationType.BF16; }   // BF16 router, uploaded by the Edge0 loader (read in place, never widened)
        else
        {
            // Streaming mode (residentQuant false) re-uploads every layer per forward: keep it F32 rather than host-quantise on that path.
            gateQt = residentQuant ? ResolveRouterQuantType(hiddenSize, moe.Gate) : QuantizationType.F32;
            gate = UploadRouter(device, staging, moe.Gate, numE, hiddenSize, gateQt);
            if (residentQuant && gateQt != QuantizationType.F32 && Interlocked.Exchange(ref s_routerFormatLogged, 1) == 0)
                Console.Error.WriteLine($"[dotLLM.Vulkan] MoE router stored {gateQt} on the device (read in place, F32 accumulate): {(long)numE * hiddenSize * (gateQt == QuantizationType.Q8_0 ? 34.0 / 32 : 2):N0} bytes per layer instead of {(long)numE * hiddenSize * 4:N0}. DOTLLM_MOE_ROUTER=f32 forces F32 (#2239).");
            if (residentQuant && Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL") == "1" && (hiddenSize & 31) == 0)
            {
                gateAlt = new();
                foreach (var (code, qt) in new[] { (1, QuantizationType.F32), (2, QuantizationType.Q8_0), (3, QuantizationType.F16), (4, QuantizationType.BF16) })
                    gateAlt[code] = UploadRouter(device, staging, moe.Gate, numE, hiddenSize, qt);
            }
        }

        // ── Routed expert banks. Each bank independently takes one of two
        //    paths based on its own resolved quant type:
        //   (1) F32 (default): dequant each per-expert slice into staging at
        //       the expert's contiguous slot, then copy the whole bank to
        //       device memory. Device buffer is ~F32 sized.
        //   (2) Resident-quant: copy each per-expert raw block slab into
        //       staging at the expert's contiguous slot, then copy. Device
        //       buffer is at a fraction of the F32 size (quant-dependent).
        long tBanks = System.Diagnostics.Stopwatch.GetTimestamp();
        VulkanDevice.Buffer w1Bank, w2Bank, w3Bank;
        if (mtpExperts is not null)
        {
            w1Bank = mtpExperts.Blobs; w2Bank = mtpExperts.Blobs; w3Bank = mtpExperts.Blobs;
        }
        else if (edge0 is not null)
        {
            w1Bank = edge0.Records; w2Bank = edge0.Records; w3Bank = edge0.Records;   // one record array, three offsets (the strided kernels)
        }
        else if (expertSlots > 0)
        {
            // #939 tiered: the banks are slot pools, filled on demand from the file; nothing is read from (or touches) the routed-expert pages here.
            w1Bank = AllocateSlotBank(device, w1Qt, moe.GateExpsRawQt, 'G', expertSlots, interm, hiddenSize);
            w2Bank = AllocateSlotBank(device, w2Qt, moe.DownExpsRawQt, 'D', expertSlots, hiddenSize, interm);
            w3Bank = AllocateSlotBank(device, w3Qt, moe.UpExpsRawQt, 'U', expertSlots, interm, hiddenSize);
        }
        else
        {
        w1Bank = UploadRoutedBankAnyQuant(
            device, staging, moe, w1Qt, kind: 'G', numE: numE, mDim: interm, kDim: hiddenSize, elemsF32: w1Elems, prealloc);
        w2Bank = UploadRoutedBankAnyQuant(
            device, staging, moe, w2Qt, kind: 'D', numE: numE, mDim: hiddenSize, kDim: interm, elemsF32: w2Elems, prealloc);
        w3Bank = UploadRoutedBankAnyQuant(
            device, staging, moe, w3Qt, kind: 'U', numE: numE, mDim: interm, kDim: hiddenSize, elemsF32: w1Elems, prealloc);
        }

        Interlocked.Add(ref s_banksTicks, System.Diagnostics.Stopwatch.GetTimestamp() - tBanks);
        // ── Shared expert (optional) ─────────────────────────────────────────
        VulkanDevice.Buffer? sharedGate = null, sharedUp = null, sharedDown = null;
        VulkanDevice.Buffer? sharedExpertGate = null;
        QuantizationType sharedQt = QuantizationType.F32;
        int numShared = moe.NumSharedExperts;
        int sharedI = moe.SharedIntermediateSize;
        bool hasShared = moe.HasSharedExpert;
        VulkanDevice.Buffer? sharedGateQ8 = null, sharedUpQ8 = null;
        bool packedShared = hasShared && numShared == 1 && moe.SharedGateRaw.Length == 1 && moe.SharedUpRaw.Length == 1 && moe.SharedDownRaw.Length == 1
            && moe.SharedGateRaw[0] != 0 && moe.SharedUpRaw[0] != 0 && moe.SharedDownRaw[0] != 0
            && SharedPackedPlan(moe.SharedGateRawQt, moe.SharedUpRawQt, moe.SharedDownRawQt, hiddenSize, sharedI, sharedPackedDefault);
        if (packedShared)
        {
            // #987: one packed Q8_0 buffer per projection serves decode (MMVQ) AND prefill (Q8_0 coopmat GEMM / small-row GEMV); the F16 copies are not built.
            sharedGate = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(device, staging, moe.SharedGateRaw[0], QuantizationType.Q8_0,
                sharedI, hiddenSize, forceF32: false, out var pgq, out _);
            sharedUp = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(device, staging, moe.SharedUpRaw[0], QuantizationType.Q8_0,
                sharedI, hiddenSize, forceF32: false, out var puq, out _);
            sharedDown = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(device, staging, moe.SharedDownRaw[0], QuantizationType.Q8_0,
                hiddenSize, sharedI, forceF32: false, out var pdq, out _);
            if (pgq != QuantizationType.Q8_0 || puq != QuantizationType.Q8_0 || pdq != QuantizationType.Q8_0)
                throw new InvalidOperationException("Shared-expert Q8_0 upload widened unexpectedly.");
            sharedQt = QuantizationType.Q8_0;
            sharedGateQ8 = sharedGate; sharedUpQ8 = sharedUp;   // aliases: LayerBundle.Dispose releases each buffer once
            Interlocked.Increment(ref PackedSharedLayerCount);
        }
        else if (hasShared && numShared > 0)
        {
            // qwen35moe convention is one shared expert per layer — upload its
            // gate/up/down directly. Larger numShared (DeepSeek family) would
            // need an outer-loop sum; deliberately not implemented here.
            long sharedGateUpElems = (long)sharedI * hiddenSize;
            long sharedDownElems = (long)hiddenSize * sharedI;
            // K must be a multiple of 32 for the F16 coopmat prefill GEMM (tiny synthetic fixtures keep F32).
            if (SharedAsF16 && hiddenSize % 32 == 0 && sharedI % 32 == 0)
            {
                sharedQt = QuantizationType.F16;
                sharedGate = UploadF32AsF16FromPointer(device, staging, moe.SharedGateProj[0], sharedGateUpElems);
                sharedUp = UploadF32AsF16FromPointer(device, staging, moe.SharedUpProj[0], sharedGateUpElems);
                sharedDown = UploadF32AsF16FromPointer(device, staging, moe.SharedDownProj[0], sharedDownElems);
            }
            else
            {
                sharedGate = UploadF32FromPointer(device, staging, moe.SharedGateProj[0], sharedGateUpElems);
                sharedUp = UploadF32FromPointer(device, staging, moe.SharedUpProj[0], sharedGateUpElems);
                sharedDown = UploadF32FromPointer(device, staging, moe.SharedDownProj[0], sharedDownElems);
            }
        }
        if (moe.SharedExpertGate is not null)
            sharedExpertGate = UploadFloatArray(device, staging, moe.SharedExpertGate);

        if (!packedShared && hasShared && numShared == 1 && SharedAsQ8 && (hiddenSize & 31) == 0
            && moe.SharedGateRawQt == QuantizationType.Q8_0 && moe.SharedUpRawQt == QuantizationType.Q8_0
            && moe.SharedGateRaw.Length == 1 && moe.SharedUpRaw.Length == 1)
        {
            sharedGateQ8 = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(device, staging, moe.SharedGateRaw[0], QuantizationType.Q8_0,
                sharedI, hiddenSize, forceF32: false, out var gq, out _);
            sharedUpQ8 = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(device, staging, moe.SharedUpRaw[0], QuantizationType.Q8_0,
                sharedI, hiddenSize, forceF32: false, out var uq, out _);
            if (gq != QuantizationType.Q8_0 || uq != QuantizationType.Q8_0)
                throw new InvalidOperationException("Shared-expert Q8_0 upload widened unexpectedly.");
        }

        // Post-attn norm weight is owned by VulkanQwen3MoeHybridWeights (uploaded
        // once at load time). The shared-expert branch needs it to re-derive
        // the RMSNormed hidden state, so the model passes it directly into
        // RecordSharedExpert from the per-layer LayerBuffers — keeping this
        // bundle self-contained and free of borrowed references.
        return new LayerBundle(
            gate, w1Bank, w2Bank, w3Bank,
            w1QuantType: w1Qt, w2QuantType: w2Qt, w3QuantType: w3Qt,
            numExperts: numE, numExpertsPerTok: moe.NumExpertsPerTok,
            intermediate: interm, normTopKProb: moe.NormTopKProb,
            hasShared: hasShared, numSharedExperts: numShared, sharedIntermediate: sharedI,
            sharedGate: sharedGate, sharedUp: sharedUp, sharedDown: sharedDown,
            sharedExpertGate: sharedExpertGate, sharedQuantType: sharedQt)
        {
            DefaultGateQt = gateQt, GateAlt = gateAlt,
            SlotCount = expertSlots,
            SharedGateQ8 = sharedGateQ8,
            SharedUpQ8 = sharedUpQ8,
            SigmoidGating = moe.SigmoidGating,
            SelectionBias = moe.SigmoidGating && moe.SelectionBias is not null ? UploadFloatArray(device, staging, moe.SelectionBias) : null,
            WeightsScale = moe.WeightsScale,
            Edge0 = edge0,
            Edge0Mtp = mtpExperts,
        };
    }

    /// <summary>
    /// Bytes of one expert of a routed bank stored raw at <paramref name="quantType"/> (the tiering unit, #939):
    /// <c>mDim</c> rows of <c>RowByteSize(kDim)</c>. Throws for a bank that would be widened to F32: tiering moves the on-disk bytes verbatim.
    /// </summary>
    internal static long TieredExpertBytes(QuantizationType quantType, QuantizationType sourceQt, char kind, int mDim, int kDim)
    {
        if (quantType == QuantizationType.F32 || quantType != sourceQt)
            throw new NotSupportedException(
                $"Expert tiering needs every routed bank to stay packed on the device, but the {kind} bank (source {sourceQt}) would be {quantType}: " +
                "there is no resident indexed kernel for it (see VulkanQwen3MoeMoeUpload.BankStaysPacked). Widening to F32 would make a slot 4-8x larger and add a dequant to every miss.");
        return Dequantize.RowByteSize(kDim, quantType) * mDim;
    }

    private static VulkanDevice.Buffer AllocateSlotBank(VulkanDevice device, QuantizationType quantType, QuantizationType sourceQt, char kind, int slots, int mDim, int kDim)
        => device.AllocateDeviceLocal(slots * TieredExpertBytes(quantType, sourceQt, kind, mDim, kDim));

    /// <summary>The raw GGUF pointer of routed bank <paramref name="kind"/> when its stored quant type is <paramref name="quantType"/>, else null.</summary>
    private static nint? RawBankPointer(MoeLayerWeights moe, char kind, QuantizationType quantType) => kind switch
    {
        'G' when moe.GateExpsRawQt == quantType => moe.GateExpsRaw,
        'D' when moe.DownExpsRawQt == quantType => moe.DownExpsRaw,
        'U' when moe.UpExpsRawQt == quantType => moe.UpExpsRaw,
        _ => null,
    };

    /// <summary>
    /// Allocates and uploads ONE routed bank at its resolved quant type —
    /// either resident-quant raw bytes or an F32 dequant, chosen independently
    /// per bank by the caller (#372). <paramref name="mDim"/>/<paramref name="kDim"/>
    /// are the bank's own output/input dims (W1/W3: mDim=intermediate,
    /// kDim=hidden; W2: mDim=hidden, kDim=intermediate — dims swap for the
    /// down projection).
    /// </summary>
    private static VulkanDevice.Buffer UploadRoutedBankAnyQuant(
        VulkanDevice device, VulkanStagingBuffer staging, MoeLayerWeights moe,
        QuantizationType quantType, char kind, int numE, int mDim, int kDim, long elemsF32, VulkanBankPrealloc? prealloc = null)
    {
        if (quantType == QuantizationType.F32)
        {
            long bankBytes = (long)numE * elemsF32 * sizeof(float);
            var bank = prealloc?.Take(bankBytes) ?? device.AllocateDeviceLocal(bankBytes);
            UploadRoutedBank(device, staging, moe, kind, bank, numE, elemsF32);
            return bank;
        }
        else
        {
            long rowBytes = Dequantize.RowByteSize(kDim, quantType);
            long perExpertBytes = rowBytes * mDim;
            long bankBytes = (long)numE * perExpertBytes;
            // #1994: the fused [E,M,K] bank is one contiguous byte-identical range of the GGUF, so DirectStorage can read it straight into a
            // device-local heap (no host copy, no file-page import penalty #1991).
            if (moe.HasRawQuantView && RawBankPointer(moe, kind, quantType) is { } rawSrc and not 0
                && VulkanWeightImportPolicy.TryLoadDirect(device, rawSrc, bankBytes, out var direct))
                return direct!;
            var bank = prealloc?.Take(bankBytes) ?? device.AllocateDeviceLocal(bankBytes);
            UploadRoutedBankResidentQuant(device, staging, moe, quantType, kind, bank, numE, perExpertBytes);
            VulkanWeightImportPolicy.NoteBankStaged(bankBytes);
            return bank;
        }
    }

    /// <summary>
    /// Walks the experts of one routed projection (W1=Gate, W2=Down, W3=Up),
    /// dequantising each per-expert slice into the staging buffer at the
    /// expert's contiguous slot, then issues a single device copy. Mirrors
    /// the CPU <c>DequantRoutedExpertsIntoScratch</c> pattern.
    /// </summary>
    private static void UploadRoutedBank(
        VulkanDevice device, VulkanStagingBuffer staging, MoeLayerWeights moe,
        char kind, VulkanDevice.Buffer bank, int numE, long perExpertElems)
    {
        long perExpertBytes = perExpertElems * sizeof(float);

        {
            for (int e = 0; e < numE; e++)
            {
                long slotOffset = (long)e * perExpertBytes;

                if (moe.HasRawQuantView)
                {
                    nint srcPtr;
                    QuantizationType qt;
                    int mDim, kDim;
                    switch (kind)
                    {
                        case 'G':
                            srcPtr = moe.GateExpsRaw; qt = moe.GateExpsRawQt;
                            mDim = moe.GateExpsMDim; kDim = moe.GateExpsKDim;
                            break;
                        case 'D':
                            srcPtr = moe.DownExpsRaw; qt = moe.DownExpsRawQt;
                            mDim = moe.DownExpsMDim; kDim = moe.DownExpsKDim;
                            break;
                        case 'U':
                            srcPtr = moe.UpExpsRaw; qt = moe.UpExpsRawQt;
                            mDim = moe.UpExpsMDim; kDim = moe.UpExpsKDim;
                            break;
                        default:
                            throw new ArgumentOutOfRangeException(nameof(kind));
                    }

                    // Per-expert row byte size — matches GGUF fused-expert layout
                    // [K, M, num_experts] with K innermost: each expert is M rows of
                    // K elements.
                    long rowBytes = Dequantize.RowByteSize(kDim, qt);
                    long perExpertSrcBytes = rowBytes * mDim;
                    nint expertSrc = srcPtr + (nint)(e * perExpertSrcBytes);
                    VulkanWeights.DequantAndUploadSlot(device, staging, expertSrc,
                        perExpertElems, qt, scale: 1.0f, bank, slotOffset);
                }
                else
                {
                    // Already-F32 fallback — used by the synthetic-fixture tests
                    // that populate MoeLayerWeights directly without a raw view.
                    // W1/W2/W3 are nint[] pointers to F32 row-major matrices.
                    nint src = kind switch
                    {
                        'G' => moe.W1[e],
                        'D' => moe.W2[e],
                        'U' => moe.W3[e],
                        _ => 0,
                    };
                    staging.UploadBytes(src, perExpertBytes, bank, slotOffset);
                }
            }
        }
    }

    /// <summary>
    /// Resident-quant variant of <see cref="UploadRoutedBank"/>. Walks the
    /// experts of one routed projection and copies the raw quant block bytes
    /// (Q6_K, Q4_K, ...) into the staging buffer at the expert's contiguous
    /// slot, then issues a single device copy. The destination layout is
    /// <c>[numExperts, M_kind, RowByteSize(K_kind, quantType)]</c> — what the
    /// matching indexed matmul shader (e.g. <c>moe_indexed_matmul_q6_k_f32.comp</c>,
    /// <c>moe_indexed_matmul_q4_k_f32.comp</c>) expects: each per-expert slab
    /// is <c>M</c> rows of <c>RowByteSize(K, quantType)</c> bytes, expert
    /// slabs contiguous. Source byte layout in <c>moe.GateExpsRaw</c> et al.
    /// matches because GGUF's fused-expert tensors store experts contiguously
    /// in the same per-row stride.
    /// </summary>
    private static void UploadRoutedBankResidentQuant(
        VulkanDevice device, VulkanStagingBuffer staging, MoeLayerWeights moe,
        QuantizationType quantType, char kind, VulkanDevice.Buffer bank, int numE, long perExpertBytes)
    {
        long totalBytes = (long)numE * perExpertBytes;
        if (!moe.HasRawQuantView)
            throw new InvalidOperationException(
                $"{quantType}-resident MoE upload requires moe.HasRawQuantView — synthetic fixtures must populate the raw view.");

        nint srcPtr;
        switch (kind)
        {
            case 'G':
                if (moe.GateExpsRawQt != quantType)
                    throw new InvalidOperationException(
                        $"{quantType}-resident upload (kind=G) requires {quantType} source, got {moe.GateExpsRawQt}.");
                srcPtr = moe.GateExpsRaw;
                break;
            case 'D':
                if (moe.DownExpsRawQt != quantType)
                    throw new InvalidOperationException(
                        $"{quantType}-resident upload (kind=D) requires {quantType} source, got {moe.DownExpsRawQt}.");
                srcPtr = moe.DownExpsRaw;
                break;
            case 'U':
                if (moe.UpExpsRawQt != quantType)
                    throw new InvalidOperationException(
                        $"{quantType}-resident upload (kind=U) requires {quantType} source, got {moe.UpExpsRawQt}.");
                srcPtr = moe.UpExpsRaw;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(kind));
        }

        // GGUF fused-expert layout [E, M, K] (K innermost) matches the bank
        // layout byte-for-byte, so the whole bank is one contiguous streamed
        // copy through the bounded staging buffer.
        staging.UploadBytes(srcPtr, totalBytes, bank);
    }

    /// <summary>
    /// Uploads an F32 matrix from an unmanaged pointer (the shared-expert
    /// projections live as <c>nint</c> in <see cref="MoeLayerWeights"/>).
    /// </summary>
    private static readonly bool SharedAsF16 =
        !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_SHARED_F16"), "0", StringComparison.Ordinal);

    /// <summary>
    /// #987: keep the shared-expert gate/up/down packed Q8_0 on the device (no F16 copies) when all three source tensors are Q8_0.
    /// <c>DOTLLM_VK_MOE_SHARED_PACKED=0</c> restores the pre-#987 layout (F16 gate/up/down + decode-only Q8_0 gate/up): same-binary control arm. Default ON for the Qwen3.6/3.5 hybrid loader (decode/prefill neutral, -197 MiB); default ON for qwen4exp too (#2239: rule 2, 3-row verify -1.5 ms, pp512 neutral; saves 470 MiB device + 3.3 GiB host peak; <c>=0</c> opts out).
    /// </summary>
    internal static bool SharedPackedEnabled(bool defaultOn)
    {
        string? v = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_SHARED_PACKED");
        return v is null || v.Length == 0 ? defaultOn : !string.Equals(v, "0", StringComparison.Ordinal);
    }

    /// <summary>True when a layer's shared gate/up/down take the packed Q8_0 upload (#987); loaders use it to skip the host F32 dequant.</summary>
    internal static bool SharedPackedPlan(QuantizationType gate, QuantizationType up, QuantizationType down, int hidden, int sharedI, bool defaultOn = true)
        => SharedPackedEnabled(defaultOn) && SharedAsQ8 && (hidden & 31) == 0 && (sharedI & 31) == 0
           && gate == QuantizationType.Q8_0 && up == QuantizationType.Q8_0 && down == QuantizationType.Q8_0;

    /// <summary>Layers uploaded with packed Q8_0 shared experts (#987): the counter that proves the fast path ran.</summary>
    internal static int PackedSharedLayerCount;

    private static readonly bool SharedAsQ8 =
        !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_SHARED_Q8"), "0", StringComparison.Ordinal);

    /// <summary>Uploads an F32 host matrix as F16 (round-to-nearest) - the shared-expert matmuls are ~3 of 28 ms/token of decode at F32.</summary>
    private static unsafe VulkanDevice.Buffer UploadF32AsF16FromPointer(
        VulkanDevice device, VulkanStagingBuffer staging, nint src, long elems)
    {
        long bytes = elems * sizeof(ushort);
        var buf = device.AllocateDeviceLocal(bytes);
        Half[] tmp = System.Buffers.ArrayPool<Half>.Shared.Rent((int)elems);
        try
        {
            System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(
                new ReadOnlySpan<float>((void*)src, (int)elems), tmp.AsSpan(0, (int)elems));
            fixed (Half* p = tmp) staging.UploadBytes((nint)p, bytes, buf);
        }
        finally
        {
            System.Buffers.ArrayPool<Half>.Shared.Return(tmp);
        }
        return buf;
    }

    private static VulkanDevice.Buffer UploadF32FromPointer(
        VulkanDevice device, VulkanStagingBuffer staging, nint src, long elems)
    {
        long bytes = elems * sizeof(float);
        var buf = device.AllocateDeviceLocal(bytes);
        staging.UploadBytes(src, bytes, buf);
        return buf;
    }

    private static VulkanDevice.Buffer UploadFloatArray(
        VulkanDevice device, VulkanStagingBuffer staging, float[] data)
    {
        long bytes = (long)data.Length * sizeof(float);
        var buf = device.AllocateDeviceLocal(bytes);
        staging.UploadFloats(data, buf);
        return buf;
    }
}
