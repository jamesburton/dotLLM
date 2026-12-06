using System.Buffers;
using System.Numerics.Tensors;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Edge0;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Edge0 (strata pack v3, latent MoE, #2183) on the CUDA Qwen4Exp host. The skeleton trunk (attention / GDN, gated residual, shared expert, head) is the stock host; the
/// routed latent MoE of each layer is split between two devices, with the routed experts NEVER resident on the GPU (the pack is 40 GB for 48 layers):
/// <list type="bullet">
/// <item><b>Router and experts on the host.</b> The BF16 router (<c>ffn_gate_inp</c>) is read in place from the skeleton mapping and the Q3_K gate/up and IQ4_NL down records in place from
/// the pack mapping (<see cref="Edge0LatentMoe.RouteTokens"/> / <see cref="Edge0LatentMoe.RunRoutedExperts"/>, the CPU model's own kernels). Per layer only the latent rows cross the link:
/// <c>tokens x used groups x latent x 2 B</c> down (F16) and the same up, instead of streaming 10 x 1.63 MB of records per layer per token.</item>
/// <item><b>D and U on the device</b> (device-tier layers): the Q8_0 matrices stay in their file blocks (one D and one U allocation per layer, 78 MB), read by the host's quantized GEMMs
/// (single-row decode reads them in place; prefill takes the host's existing bounded F16 weight-dequant scratch, #495). Everything between D and U (the column scale, the per-group weighted sum) is on the host.</item>
/// <item><b>Host-tier layers</b> (<c>--n-cpu-moe N</c> / <c>auto</c> when D and U do not fit): the whole latent MoE runs on the host (<see cref="Edge0LatentMoe.ForwardBf16Router"/>); the shared expert still runs on the device.</item>
/// </list>
/// Not here (follow-ups): Q3_K / IQ4_NL GEMV kernels reading the records on the device (CUDA has no packed Q3_K matmul) with a streaming ring, runtime LoRA on the experts (#2260: refused by name), the MTP draft head.
/// </summary>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    private Edge0Host? _edge0;

    /// <summary>Why an Edge0 model takes no MTP head on CUDA: the head's latent MoE has no routed path on this host (#2274).</summary>
    internal const string Edge0MtpRefusal = "the Edge0 MTP head is not supported on the CUDA qwen4exp host (the head's latent MoE has no routed path here, #2274); run without --mtp-head / the mtp/ folder, or use the Vulkan or CPU backend";

    /// <summary>Test seam: called with the layer index of every Edge0 routed-MoE forward (null in production).</summary>
    internal Action<int>? Edge0RoutedLayerProbe { get; set; }

    /// <summary>The Edge0 state (pack, placement, counters) of an Edge0 model; null for every other checkpoint.</summary>
    internal Edge0Host? Edge0 => _edge0;

    /// <summary>Deliberately wrong behaviours of the Edge0 device-tier path (mutation tests only); <see cref="Edge0Mutant.None"/> in production.</summary>
    internal enum Edge0Mutant
    {
        /// <summary>Production.</summary>
        None,
        /// <summary>D of group <c>(g + 1) % G</c> instead of <c>g</c>.</summary>
        WrongDGroup,
        /// <summary>U of group <c>(g + 1) % G</c> instead of <c>g</c>.</summary>
        WrongUGroup,
        /// <summary>The Q3_K column scale <c>1/s</c> is not applied.</summary>
        NoColumnScale,
        /// <summary>Every layer takes the host tier whatever the plan says (numerically identical to the device tier: only the per-layer tier counters can tell).</summary>
        ForceHostTier,
        /// <summary>The group sums <c>z_g</c> of different groups are interchanged (z of the lowest used group goes through the highest used group's U).</summary>
        SwapGroupSums,
    }

    /// <summary>Test seam: see <see cref="Edge0Mutant"/>.</summary>
    internal Edge0Mutant Edge0Mutation { get; set; }

    /// <summary>The device and host state of an Edge0 model: the opened pack and n-gram file (owned), the host pool, the per-layer D / U device buffers and the F16 scratch.</summary>
    internal sealed class Edge0Host : IDisposable
    {
        /// <summary>The strata pack.</summary>
        internal Edge0Pack Pack { get; }
        /// <summary>The FP8 n-gram file.</summary>
        internal GgufFile Ple { get; }
        /// <summary>Host pool shared by the router, the experts and the n-gram layer's projections (a second pool oversubscribes the cores, #2184).</summary>
        internal ComputeThreadPool Pool { get; }
        /// <summary>Layers below this index run their whole latent MoE on the host.</summary>
        internal int CpuLayers { get; }
        /// <summary>BF16 router pointer (skeleton mapping) of each layer.</summary>
        internal nint[] Router { get; }
        /// <summary>Device D block of each layer (0 for a host-tier layer).</summary>
        internal nint[] D { get; }
        /// <summary>Device U block of each layer (0 for a host-tier layer).</summary>
        internal nint[] U { get; }
        /// <summary>Per layer: forwards that ran on the device tier (D / U on the GPU).</summary>
        internal int[] DeviceTierRuns { get; }
        /// <summary>Per layer: forwards that ran on the host tier.</summary>
        internal int[] HostTierRuns { get; }
        /// <summary>Device bytes of the D / U uploads.</summary>
        internal long DuBytes { get; private set; }

        // F16 device scratch (grow-only): the block input, the D output of every used group, one group's z and one group's U output.
        internal nint XF16, Xl, Z, Uo;
        internal long XF16Bytes, XlBytes, ZBytes, UoBytes;
        private bool _uploadsFreed;

        internal Edge0Host(Edge0Pack pack, GgufFile ple, int cpuLayers, ComputeThreadPool pool, int layers)
        {
            Pack = pack; Ple = ple; Pool = pool; CpuLayers = cpuLayers;
            Router = new nint[layers]; D = new nint[layers]; U = new nint[layers];
            DeviceTierRuns = new int[layers]; HostTierRuns = new int[layers];
        }

        /// <summary>Records layer <paramref name="il"/>'s router pointer and, for a device-tier layer, uploads its D and U (raw Q8_0 blocks, one allocation each).</summary>
        internal void UploadLayer(int il, IReadOnlyDictionary<string, GgufTensorDescriptor> tensors, GgufDataBase dataBase, List<nint> allocs)
        {
            var router = tensors[$"blk.{il}.ffn_gate_inp.weight"];
            if (router.QuantizationType != QuantizationType.BF16)
                throw new NotSupportedException($"Edge0 router blk.{il}.ffn_gate_inp.weight is {router.QuantizationType}; the in-place host router reads BF16.");
            Router[il] = dataBase.Of(router);
            if (il < CpuLayers) return;
            D[il] = AllocDevice(Pack.DLayerBytes, allocs);
            CopyHtoD(D[il], Pack.D(il, 0), Pack.DLayerBytes);
            U[il] = AllocDevice(Pack.ULayerBytes, allocs);
            CopyHtoD(U[il], Pack.U(il, 0), Pack.ULayerBytes);
            DuBytes += Pack.DLayerBytes + Pack.ULayerBytes;
        }

        /// <summary>Frees the pool and the F16 scratch only (the failed-load path: the uploads are in the caller's allocation list and the files stay with the caller).</summary>
        internal void DisposeScratchAndPool()
        {
            if (XF16 != 0) CudaDriverApi.cuMemFree_v2(XF16);
            if (Xl != 0) CudaDriverApi.cuMemFree_v2(Xl);
            if (Z != 0) CudaDriverApi.cuMemFree_v2(Z);
            if (Uo != 0) CudaDriverApi.cuMemFree_v2(Uo);
            XF16 = Xl = Z = Uo = 0;
            Pool.Dispose();
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (!_uploadsFreed)
            {
                _uploadsFreed = true;
                for (int i = 0; i < D.Length; i++)
                {
                    if (D[i] != 0) CudaDriverApi.cuMemFree_v2(D[i]);
                    if (U[i] != 0) CudaDriverApi.cuMemFree_v2(U[i]);
                    D[i] = U[i] = 0;
                }
                DisposeScratchAndPool();
                Pack.Dispose();
                Ple.Dispose();
            }
        }
    }

    /// <summary>
    /// Placement and admission of an Edge0 model before any upload (#2183): the device weights are the trunk (without the host-side router) plus every layer's D and U;
    /// leading layers whose D / U do not fit run on the host (<c>--n-cpu-moe</c> / <c>auto</c>), and what still does not fit is refused, never spilled (#1848). The routed
    /// experts are not planned: they are never on the device.
    /// </summary>
    internal static (int CpuLayers, string Summary) PlanEdge0(MoeOffloadOptions options, GgufFile gguf, ModelConfig config, Edge0Pack pack, int attentionLayers)
    {
        var routed = new long[config.NumLayers];
        Array.Fill(routed, pack.DLayerBytes + pack.ULayerBytes);
        long weightBytes = EstimateDeviceWeightBytes(gguf, config, routerOnHost: true) + routed.Sum();
        CudaDriverApi.cuMemGetInfo_v2(out nuint free, out _).ThrowOnError();
        int ctx = Math.Min(options.ContextTokens ?? 4096, config.MaxSequenceLength);
        long kvBytes = (long)ctx * attentionLayers * 2 * config.NumKvHeads * config.HeadDim * sizeof(ushort);
        long reserve = (options.ReserveMib ?? 512) * 1048576L + kvBytes;
        int cpu = PlanAndAdmit(options, routed, weightBytes, (long)free, reserve, ringBytes: 0, out long kept);
        int n = Math.Min(cpu, config.NumLayers);
        string summary = $"Edge0: latent MoE on the host for {n} of {config.NumLayers} layer(s) (--n-cpu-moe {(cpu == MoeOffloadOptions.AllLayers ? "all" : cpu.ToString())}); " +
            $"routed experts (Q3_K gate/up, IQ4_NL down, {pack.ExpertRecordBytes} B records) read in place from the pack on the host, router read in place (BF16); " +
            $"D / U (Q8_0) on the device for {config.NumLayers - n} layer(s): {(weightBytes - kept) / 1048576} MiB device weights, {(long)free / 1048576} MiB free, {reserve / 1048576} MiB reserved (KV for {ctx} tokens included).";
        return (cpu, summary);
    }

    /// <summary>The shared expert of an Edge0 layer on the device (raw file blocks, read in place by the quantized GEMMs) and the sigmoid gate; no router, no routed banks.</summary>
    private static DeviceMoe UploadEdge0SharedMoe(int il, GgufDataBase dataBase, IReadOnlyDictionary<string, GgufTensorDescriptor> tensors, ModelConfig config, List<nint> allocs)
    {
        var moe = config.Moe!;
        string p = $"blk.{il}.";
        int hidden = config.HiddenSize, sharedI = moe.SharedExpertIntermediateSize ?? moe.MoeIntermediateSize;
        var sg = tensors[p + "ffn_gate_shexp.weight"]; var su = tensors[p + "ffn_up_shexp.weight"]; var sd = tensors[p + "ffn_down_shexp.weight"];
        var gateInp = tensors[p + "ffn_gate_inp_shexp.weight"];
        return new DeviceMoe
        {
            GateRouterDevice = 0,
            NumExperts = moe.NumExperts,
            NumExpertsPerTok = moe.NumExpertsPerTok,
            IntermediateSize = moe.MoeIntermediateSize,
            NormTopKProb = moe.NormTopKProb,
            SharedGateDevice = [UploadRawTensor(dataBase, sg, allocs)],
            SharedUpDevice = [UploadRawTensor(dataBase, su, allocs)],
            SharedDownDevice = [UploadRawTensor(dataBase, sd, allocs)],
            SharedIntermediateSize = sharedI,
            SharedExpertGateDevice = UploadF32Tensor(dataBase, gateInp, hidden, allocs),
            SharedRaw = true, SharedGateQt = sg.QuantizationType, SharedUpQt = su.QuantizationType, SharedDownQt = sd.QuantizationType,
        };
    }

    /// <summary>
    /// Refuses an adapter with a routed-expert or router target on an Edge0 model (#2183, #2260): those sites have no hook on a latent-MoE layer (the experts are the pack's shared
    /// D / U-conditioned records and the router runs on the host), so applying the rest would silently drop them. Attention, GDN and shared-expert sites are unaffected.
    /// </summary>
    private static void RequireNoEdge0MoeSites(ILoraAdapter adapter)
    {
        var entries = adapter.EnumerateWeights();
        if (entries is null) return;   // RequireKnownSites has already refused a non-enumerable adapter
        List<string>? bad = null;
        foreach (var (layer, proj, _, _) in entries)
        {
            var kind = Qwen3MoeHybridLora.Classify(proj);
            if (kind is Qwen3MoeHybridLora.SiteKind.Expert or Qwen3MoeHybridLora.SiteKind.Router) (bad ??= []).Add($"layer {layer} '{proj}'");
        }
        if (bad is null) return;
        string sites = string.Join(", ", bad.Take(8)) + (bad.Count > 8 ? $", and {bad.Count - 8} more" : "");
        throw new LoraNotSupportedException(
            $"LoRA '{adapter.Name}': an Edge0 latent-MoE layer has no LoRA hook for routed-expert or router targets ({sites}); the adapter is refused rather than half applied (#2260). " +
            "Attention, Gated-DeltaNet and shared-expert targets are adaptable on their own.");
    }

    /// <summary>
    /// The routed half of one Edge0 layer (<paramref name="il"/>, passed by the caller) for <paramref name="T"/> rows: reads the block input from <paramref name="x"/> (device, F32) and leaves the
    /// routed result in <paramref name="y"/> (device, F32, fully overwritten). Semantics are those of <see cref="Edge0LatentMoe"/> (docs/EDGE0_PACK_FORMAT.md section 1).
    /// </summary>
    /// <remarks>
    /// Precision rule 1 (#1107): the block input crosses the link as F16 (narrowed on the device, <c>2 T H</c> bytes) and the host-tier result comes back as F16 (<c>2 T H</c> bytes), widened
    /// in registers by <c>moe_add_f16_f32</c>; neither side stores an F32 copy of the whole tensor. The host widens one <see cref="Edge0LatentMoe.MaxHostChunkTokens"/> chunk at a time into a bounded F32
    /// scratch for the CPU kernels (that scratch is the CPU model's own working format, not a staging copy). Before: <c>8 T H</c> bytes per layer over the link; now <c>4 T H</c>.
    /// F16 rather than BF16: the existing device convert kernels are F16, and F16 has 3 more mantissa bits (the block input is a normed activation); a value past the F16 range is refused by name.
    /// </remarks>
    private void ForwardEdge0Routed(int il, int T, nint x, nint y)
    {
        var e0 = _edge0!;
        Edge0RoutedLayerProbe?.Invoke(il);
        var pack = e0.Pack;
        var moeCfg = Config.Moe!;
        int H = Config.HiddenSize, k = moeCfg.NumExpertsPerTok;
        bool norm = moeCfg.NormTopKProb;
        nint streamH = _stream.Handle;
        long f16Bytes = (long)T * H * sizeof(ushort);
        Q4Ensure(ref e0.XF16, ref e0.XF16Bytes, f16Bytes, "Edge0 block input (F16)");
        Q4Ensure(ref e0.Uo, ref e0.UoBytes, f16Bytes, "Edge0 U / host-tier output (F16)");
        _kernels.LaunchConvertF32ToF16(x, e0.XF16, checked(T * H), streamH);
        Half[] hx = ArrayPool<Half>.Shared.Rent(T * H);
        try
        {
            _stream.Synchronize();
            fixed (Half* p = hx) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, e0.XF16, (nuint)f16Bytes).ThrowOnError();

            bool hostTier = il < e0.CpuLayers || Edge0Mutation == Edge0Mutant.ForceHostTier;
            if (hostTier)
            {
                e0.HostTierRuns[il]++;
                Half[] hy = ArrayPool<Half>.Shared.Rent(T * H);
                float[] cx = ArrayPool<float>.Shared.Rent(Edge0LatentMoe.MaxHostChunkTokens * H);
                float[] cy = ArrayPool<float>.Shared.Rent(Edge0LatentMoe.MaxHostChunkTokens * H);
                try
                {
                    Edge0LatentMoe.SharedExpert? none = null;
                    for (int t0 = 0; t0 < T; t0 += Edge0LatentMoe.MaxHostChunkTokens)
                    {
                        int tc = Math.Min(Edge0LatentMoe.MaxHostChunkTokens, T - t0);
                        WidenChunk(hx, t0, tc, H, cx, il);
                        Edge0LatentMoe.ForwardBf16Router(pack, il, e0.Router[il], k, norm, in none, cx.AsSpan(0, tc * H), cy.AsSpan(0, tc * H), tc, e0.Pool);
                        NarrowToF16(cy.AsSpan(0, tc * H), hy.AsSpan(t0 * H, tc * H), il, "host-tier routed output");
                    }
                    fixed (Half* p = hy) CudaDriverApi.cuMemcpyHtoDAsync_v2(e0.Uo, (nint)p, (nuint)f16Bytes, streamH).ThrowOnError();
                    _kernels.LaunchMoeZeroF32(y, T * H, streamH);
                    _kernels.LaunchMoeAddF16F32(y, e0.Uo, T * H, 1f, streamH);   // y = 0 + h: the F16 -> F32 widen happens in registers
                    _stream.Synchronize();   // the pooled F16 staging is returned below
                }
                finally { ArrayPool<Half>.Shared.Return(hy); ArrayPool<float>.Shared.Return(cx); ArrayPool<float>.Shared.Return(cy); }
                return;
            }

            if (e0.D[il] == 0 || e0.U[il] == 0)
                throw new InvalidOperationException($"Edge0 layer {il} has no device D / U (it is a host-tier layer).");
            e0.DeviceTierRuns[il]++;
            ForwardEdge0DeviceTier(il, T, hx, y);
        }
        finally { ArrayPool<Half>.Shared.Return(hx); }
    }

    /// <summary>Widens rows <c>[t0, t0 + tc)</c> of the F16 block input into <paramref name="dst"/> (F32, <c>tc * H</c>), refusing a non-finite value (an F16 overflow of the block input) by name.</summary>
    internal static void WidenChunk(Half[] src, int t0, int tc, int H, float[] dst, int layer)
    {
        TensorPrimitives.ConvertToSingle(src.AsSpan(t0 * H, tc * H), dst.AsSpan(0, tc * H));
        for (int i = 0; i < tc * H; i++)
            if (!float.IsFinite(dst[i]))
                throw new InvalidOperationException($"Edge0 layer {layer}: the block input has a non-finite value after the F16 narrowing (row {t0 + i / H}, column {i % H}; the F16 range is +-65504); refusing rather than routing on infinity.");
    }

    /// <summary>Narrows F32 to F16 for the link, refusing a value F16 cannot hold (|v| &gt; 65000 or NaN) by name instead of letting it become infinity.</summary>
    internal static void NarrowToF16(ReadOnlySpan<float> src, Span<Half> dst, int layer, string what)
    {
        for (int i = 0; i < src.Length; i++)
            if (!(MathF.Abs(src[i]) <= 65000f))
                throw new InvalidOperationException($"Edge0 layer {layer}: the {what} has |value| {src[i]} outside the F16 range of the device link (limit 65000); refusing rather than overflowing to infinity.");
        TensorPrimitives.ConvertToHalf(src, dst);
    }

    private void ForwardEdge0DeviceTier(int il, int T, Half[] hx, nint y)
    {
        var e0 = _edge0!;
        var pack = e0.Pack;
        var moeCfg = Config.Moe!;
        int H = Config.HiddenSize, L = pack.Latent, G = pack.Groups, k = moeCfg.NumExpertsPerTok, V = T * k;
        bool norm = moeCfg.NormTopKProb;
        nint streamH = _stream.Handle;
        int[] assignE = ArrayPool<int>.Shared.Rent(V);
        float[] assignW = ArrayPool<float>.Shared.Rent(V);
        float[] routeX = ArrayPool<float>.Shared.Rent(Edge0LatentMoe.MaxHostChunkTokens * H);   // one chunk of the widened block input (the CPU kernels' working format)
        try
        {
            // 1. routing on the host (BF16 router in place), in the CPU model's own chunks
            for (int t0 = 0; t0 < T; t0 += Edge0LatentMoe.MaxHostChunkTokens)
            {
                int tc = Math.Min(Edge0LatentMoe.MaxHostChunkTokens, T - t0);
                WidenChunk(hx, t0, tc, H, routeX, il);
                Edge0LatentMoe.RouteTokens(pack, e0.Router[il], k, norm, routeX.AsSpan(0, tc * H),
                    assignE.AsSpan(t0 * k, tc * k), assignW.AsSpan(t0 * k, tc * k), tc, e0.Pool);
            }
            ReadOnlySpan<int> labels = pack.Labels(il);
            Span<int> slotOf = stackalloc int[G];
            slotOf.Fill(-1);
            Span<bool> used = stackalloc bool[G];
            for (int v = 0; v < V; v++) used[labels[assignE[v]]] = true;
            Span<int> usedGroups = stackalloc int[G];
            int nUsed = 0;
            for (int g = 0; g < G; g++) if (used[g]) { slotOf[g] = nUsed; usedGroups[nUsed++] = g; }

            // 2. D for the used groups on the device (F16 out): xl_g = D_g x
            Q4Ensure(ref e0.Xl, ref e0.XlBytes, (long)nUsed * T * L * sizeof(ushort), "Edge0 D output (F16, used groups)");
            Q4Ensure(ref e0.Z, ref e0.ZBytes, (long)T * L * sizeof(ushort), "Edge0 group sum z (F16)");
            Q4Ensure(ref e0.Uo, ref e0.UoBytes, (long)T * H * sizeof(ushort), "Edge0 U output (F16)");
            // e0.XF16 already holds the F16 block input (ForwardEdge0Routed narrowed it on the device and shared it with the router).
            for (int u = 0; u < nUsed; u++)
            {
                int g = usedGroups[u];
                int gd = Edge0Mutation == Edge0Mutant.WrongDGroup ? (g + 1) % G : g;
                Q4Gemm(e0.D[il] + (nint)((long)gd * L * pack.DRowBytes), pack.LatentDenseType, e0.XF16, true,
                    e0.Xl + (nint)((long)u * T * L * sizeof(ushort)), true, L, H, T);
            }
            _stream.Synchronize();
            long xlElems = (long)nUsed * T * L;
            Half[] xl = ArrayPool<Half>.Shared.Rent((int)xlElems);
            float[] z = ArrayPool<float>.Shared.Rent((int)xlElems);
            float[] lat = ArrayPool<float>.Shared.Rent(Edge0LatentMoe.MaxHostChunkTokens * k * L);
            float[] yv = ArrayPool<float>.Shared.Rent(Edge0LatentMoe.MaxHostChunkTokens * k * L);
            try
            {
                fixed (Half* p = xl) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, e0.Xl, (nuint)(xlElems * sizeof(ushort))).ThrowOnError();
                Array.Clear(z, 0, (int)xlElems);

                // 3. per (token, expert) pair: group latent row times 1/s (Q3_K build), then the experts read in place from the pack
                ReadOnlySpan<float> inv = Edge0Mutation == Edge0Mutant.NoColumnScale ? default : pack.InverseColumnScale(il);
                for (int t0 = 0; t0 < T; t0 += Edge0LatentMoe.MaxHostChunkTokens)
                {
                    int tc = Math.Min(Edge0LatentMoe.MaxHostChunkTokens, T - t0);
                    for (int v = 0; v < tc * k; v++)
                    {
                        int t = t0 + v / k, e = assignE[t0 * k + v], u = slotOf[labels[e]];
                        var src = xl.AsSpan((int)(((long)u * T + t) * L), L);
                        var dst = lat.AsSpan(v * L, L);
                        if (inv.IsEmpty) for (int c = 0; c < L; c++) dst[c] = (float)src[c];
                        else for (int c = 0; c < L; c++) dst[c] = (float)src[c] * inv[c];
                    }
                    Edge0LatentMoe.RunRoutedExperts(pack, il, k, tc, assignE.AsSpan(t0 * k, tc * k), assignW.AsSpan(t0 * k, tc * k),
                        lat.AsSpan(0, tc * k * L), yv.AsSpan(0, tc * k * L), e0.Pool);
                    // z[g][t] = sum over the token's experts of group g, in expert order (the CPU model's order)
                    for (int v = 0; v < tc * k; v++)
                    {
                        int t = t0 + v / k, u = slotOf[labels[assignE[t0 * k + v]]];
                        var zr = z.AsSpan((int)(((long)u * T + t) * L), L);
                        TensorPrimitives.Add(zr, yv.AsSpan(v * L, L), zr);
                    }
                }

                // 4. U per used group in ascending group order, F32-accumulated into y (the CPU model's order)
                _kernels.LaunchMoeZeroF32(y, T * H, streamH);
                Half[] zh = ArrayPool<Half>.Shared.Rent(T * L);
                try
                {
                    for (int u = 0; u < nUsed; u++)
                    {
                        int g = usedGroups[u];
                        int zu = Edge0Mutation == Edge0Mutant.SwapGroupSums ? nUsed - 1 - u : u;
                        ConvertZToF16(z.AsSpan((int)((long)zu * T * L), T * L), zh, il, g);
                        fixed (Half* p = zh) CudaDriverApi.cuMemcpyHtoDAsync_v2(e0.Z, (nint)p, (nuint)((long)T * L * sizeof(ushort)), streamH).ThrowOnError();
                        int gu = Edge0Mutation == Edge0Mutant.WrongUGroup ? (g + 1) % G : g;
                        Q4Gemm(e0.U[il] + (nint)((long)gu * H * pack.URowBytes), pack.LatentDenseType, e0.Z, true, e0.Uo, true, H, L, T);
                        _kernels.LaunchMoeAddF16F32(y, e0.Uo, T * H, 1f, streamH);
                    }
                }
                finally { ArrayPool<Half>.Shared.Return(zh); }
            }
            finally
            {
                ArrayPool<Half>.Shared.Return(xl); ArrayPool<float>.Shared.Return(z);
                ArrayPool<float>.Shared.Return(lat); ArrayPool<float>.Shared.Return(yv);
            }
        }
        finally { ArrayPool<int>.Shared.Return(assignE); ArrayPool<float>.Shared.Return(assignW); ArrayPool<float>.Shared.Return(routeX); }
    }

    /// <summary>Rounds the group sum to F16 for the U GEMM (the Vulkan host rounds the same value); refuses a value F16 cannot hold instead of letting it become infinity.</summary>
    internal static void ConvertZToF16(ReadOnlySpan<float> z, Half[] dst, int layer, int group)
    {
        for (int i = 0; i < z.Length; i++)
        {
            float v = z[i];
            if (!(MathF.Abs(v) <= 65000f))
                throw new InvalidOperationException($"Edge0 layer {layer} group {group}: the latent group sum z has |z| = {v} (limit 65000; NaN counts), outside the F16 range the U GEMM reads (element {i} of the group's {z.Length} values); refusing rather than overflowing to infinity.");
            dst[i] = (Half)v;
        }
    }
}
