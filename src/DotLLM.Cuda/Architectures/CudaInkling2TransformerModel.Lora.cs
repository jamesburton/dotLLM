using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// An Inkling 2 runtime-LoRA adapter staged on the device (#2165, #2143): the factors of every site as resident F16 (<see cref="CudaLoraWeightsF16"/>: no F32 widen, scale <c>alpha / rank</c> applied in the kernel,
/// F32 accumulation, any rank) plus, per layer and expert projection kind (gate, up, down), the two device pointer tables <c>[experts]</c> the indexed expert kernels read (<c>0</c> = expert not adapted).
/// </summary>
internal sealed unsafe class CudaInkling2LoraAdapter : IDisposable
{
    private readonly List<nint> _tables = [];
    private bool _disposed;

    /// <summary>The F16 factors of every site.</summary>
    public CudaLoraWeightsF16 Weights { get; }

    /// <summary>The adapter this staging was made from.</summary>
    public ILoraAdapter Source => Weights.Source;

    /// <summary>LoRA rank.</summary>
    public int Rank => Weights.Rank;

    /// <summary><c>alpha / rank</c>.</summary>
    public float Scale => Weights.Scale;

    /// <summary>Expert pointer tables, <c>[layer, kind]</c> (kind 0 gate, 1 up, 2 down): device address of an <c>[experts]</c> array of F16 factor addresses, or 0 when the layer has no adapted expert of that kind.</summary>
    public nint[,] ATab { get; }

    /// <inheritdoc cref="ATab"/>
    public nint[,] BTab { get; }

    /// <summary>Resident device bytes (factors + tables).</summary>
    public long DeviceBytes { get; private set; }

    private CudaInkling2LoraAdapter(CudaLoraWeightsF16 weights, int layers) { Weights = weights; ATab = new nint[layers, 3]; BTab = new nint[layers, 3]; DeviceBytes = weights.DeviceBytes; }

    /// <summary>Device bytes <see cref="Stage"/> will need for <paramref name="adapter"/> (factors at F16 + the expert tables), for the admission check that runs before any upload.</summary>
    public static long EstimateBytes(ILoraAdapter adapter, int layers, int experts)
    {
        long bytes = 0;
        foreach (var (_, _, _, w) in adapter.EnumerateWeights()!) bytes += ((long)adapter.Rank * w.InputDim + (long)w.OutputDim * adapter.Rank) * sizeof(ushort);
        return bytes + (long)layers * 3 * 2 * experts * sizeof(ulong);
    }

    /// <summary>Stages every site of <paramref name="adapter"/> (already admitted by <c>Inkling2Lora.Validate</c>) on the current device.</summary>
    public static CudaInkling2LoraAdapter Stage(ILoraAdapter adapter, int layers, int experts)
    {
        var weights = CudaLoraWeightsF16.Stage(adapter);
        var staged = new CudaInkling2LoraAdapter(weights, layers);
        try
        {
            string[] kinds = ["gate_proj", "up_proj", "down_proj"];
            var names = Inkling2Lora.ExpertSiteNames(experts);
            string[][] perKind = [names.Gate, names.Up, names.Down];
            var a = new ulong[experts]; var b = new ulong[experts];
            for (int layer = 0; layer < layers; layer++)
                for (int k = 0; k < 3; k++)
                {
                    bool any = false;
                    for (int e = 0; e < experts; e++)
                    {
                        if (weights.TryGet(layer, perKind[k][e], out nint aDev, out nint bDev, out _, out _)) { a[e] = (ulong)aDev; b[e] = (ulong)bDev; any = true; }
                        else { a[e] = 0; b[e] = 0; }
                    }
                    if (!any) continue;
                    staged.ATab[layer, k] = staged.UploadTable(a);
                    staged.BTab[layer, k] = staged.UploadTable(b);
                }
            _ = kinds;
        }
        catch { staged.Dispose(); throw; }
        return staged;
    }

    private nint UploadTable(ulong[] table)
    {
        long bytes = (long)table.Length * sizeof(ulong);
        CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)bytes).ThrowOnError();
        _tables.Add(dev);
        fixed (ulong* p = table) CudaDriverApi.cuMemcpyHtoD_v2(dev, (nint)p, (nuint)bytes).ThrowOnError();
        DeviceBytes += bytes;
        return dev;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (nint t in _tables) CudaDriverApi.cuMemFree_v2(t);
        _tables.Clear();
        Weights.Dispose();
    }
}

/// <summary>
/// Runtime LoRA on the CUDA Inkling 2 model (#2165, #2143): the mirror of the CPU reference and the Vulkan model, the same site contract (<see cref="Inkling2Lora"/>): every projection is an adapter site (the dense
/// projections, the router, the routed experts gate / up / down and the loop controllers). Factors are resident F16 (<see cref="CudaInkling2LoraAdapter"/>), widened in registers, F32 accumulation; <b>no rank cap and
/// no site-count cap</b>. A dense delta is the fused low-rank kernel of <c>native/kernels/lora_delta_f16.cu</c> (two stream-ordered launches through a stage-1 tmp that is BF16 by default, F32 with
/// <c>DOTLLM_LORA_TMP=f32</c>; any other value is an error): <c>y += (alpha / rank) A (B x)</c> with one rounding to F16, right after the base projection. The routed experts use the indexed form of the same kernels:
/// row p (a (token, slot) pair) picks the factors of its expert from the per-layer pointer table, an expert the adapter does not target contributes exactly zero, and the deltas join INSIDE the fused MoE kernels
/// where the merged weight would act: the router delta before the sigmoid / selection bias / top-k; the gate / up deltas after the per-expert scale and before SITU; the down delta after the scale and before the routing
/// weight. The layer key is the PHYSICAL layer, so a looped core layer is adapted on every pass; the loop controllers are adapted only where they run (passes after the first). A null adapter, an adapter whose
/// <c>alpha / rank</c> is 0 and an adapter without entries run the exact base kernels (no LoRA variant, no launch).
/// </summary>
public sealed unsafe partial class CudaInkling2TransformerModel
{
    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>False: the image prefill is not implemented on CUDA at all yet (#2176); it never silently drops an adapter.</summary>
    public bool SupportsImageLora => false;

    private ILoraAdapter? _loraValidated;
    private CudaInkling2LoraAdapter? _loraCached;
    private CudaInkling2LoraAdapter? _lora;       // the adapter of the forward in flight (null = base kernels)
    private nint _loraTmp, _rDelta, _guDelta, _dDelta, _nullTab;
    private long _loraTmpBytes, _rDeltaBytes, _guDeltaBytes, _dDeltaBytes;

    /// <summary>Test seam: the projection name skipped by <see cref="CudaInkling2Mutant.LoraSkipSite"/> (a trailing <c>*</c> matches a prefix).</summary>
    internal string? LoraMutantSite { get; set; }

    /// <summary>Test seam: stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (BF16 by default).</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    private static bool? s_tmpBf16Env;

    private bool TmpBf16 => LoraTmpBf16Override ?? (s_tmpBf16Env ??= ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <summary>Parses <c>DOTLLM_LORA_TMP</c>: unset / empty / <c>bf16</c> = BF16 (the default, precision rule 1, #2142), <c>f32</c> = F32; any other value throws.</summary>
    internal static bool ParseLoraTmpEnv(string? v) => string.IsNullOrWhiteSpace(v) || v.Equals("bf16", StringComparison.OrdinalIgnoreCase) ? true
        : v.Equals("f32", StringComparison.OrdinalIgnoreCase) ? false
        : throw new ArgumentException($"DOTLLM_LORA_TMP='{v}' is not one of f32, bf16.");

    /// <summary>Delta stage launches issued (proof hook: the LoRA kernels ran), dense and expert-indexed.</summary>
    internal long LoraDenseLaunches { get; private set; }

    /// <summary>Indexed (routed-expert) delta stage launches issued.</summary>
    internal long LoraExpertLaunches { get; private set; }

    /// <summary>Device bytes of the adapter last staged.</summary>
    internal long LastLoraDeviceBytes => _loraCached?.DeviceBytes ?? 0;

    /// <inheritdoc/>
    /// <remarks>Whole-adapter admission before any device work (<see cref="Inkling2Lora.Validate"/>); there is no rank or site-count limit.</remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        Inkling2Lora.Validate(adapter, Config, nameof(CudaInkling2TransformerModel));
        _loraValidated = adapter;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter);

    /// <inheritdoc/>
    /// <remarks>An MTP state means a speculative decoder (the DSpark drafter, #2177) which this model does not host: refused by name, never ignored.</remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        if (mtpState is not null) throw new NotSupportedException(DrafterRefusal);
        return ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, adapter);
    }

    /// <summary>
    /// Makes <paramref name="adapter"/> the active adapter of the next forward: admits it whole, stages it (cached for the last adapter used) and sizes the delta scratch. A null adapter, an adapter whose scale
    /// <c>alpha / rank</c> is 0 and an adapter with no entries leave <c>_lora</c> null, i.e. the forward runs the exact base kernels.
    /// </summary>
    private void BeginLora(ILoraAdapter? adapter)
    {
        _lora = null;
        if (adapter is null) return;
        RequireAdapterAcceptable(adapter);
        if (adapter.Alpha == 0f || adapter.EnumerateWeights() is not { } entries || !entries.Any()) return;
        if (!_k.HasLora) throw new NotSupportedException("CUDA Inkling 2 LoRA: lora_delta_f16.ptx lacks the F16-activation entry points (stale PTX directory); rebuild native/ptx (native/build_ptx.bat).");
        if (!ReferenceEquals(_loraCached?.Source, adapter))
        {
            // A forward is synchronous (the stream is drained before it returns), so nothing in flight still reads the previous adapter's buffers.
            _stream.Synchronize();
            _loraCached?.Dispose();
            _loraCached = null;
            CudaAdmission.EnsureFits($"Inkling 2 LoRA adapter '{adapter.Name}' (rank {adapter.Rank})", CudaInkling2LoraAdapter.EstimateBytes(adapter, _nPhys, _experts),
                remedies: "Use a lower-rank adapter or fewer adapted sites.");
            _loraCached = CudaInkling2LoraAdapter.Stage(adapter, _nPhys, _experts);
        }
        var st = _loraCached!;
        int rank = st.Rank;
        long pairs = (long)_chunk * Math.Max(1, _topk);
        EnsureLoraScratch(ref _loraTmp, ref _loraTmpBytes, Math.Max(pairs, _chunk) * rank * sizeof(float), "LoRA stage-1 tmp");
        EnsureLoraScratch(ref _rDelta, ref _rDeltaBytes, (long)_chunk * _experts * sizeof(ushort) + 4, "LoRA router delta");
        EnsureLoraScratch(ref _guDelta, ref _guDeltaBytes, pairs * 2 * _ff * sizeof(ushort) + 4, "LoRA gate/up delta");
        EnsureLoraScratch(ref _dDelta, ref _dDeltaBytes, pairs * _H * sizeof(ushort) + 4, "LoRA down delta");
        if (_nullTab == 0)
        {
            nint z = Alloc((long)_experts * sizeof(ulong));
            CudaDriverApi.cuMemsetD8_v2(z, 0, (nuint)((long)_experts * sizeof(ulong))).ThrowOnError();
            _nullTab = z;
        }
        _lora = st;
    }

    private void EndLora() => _lora = null;

    private void EnsureLoraScratch(ref nint p, ref long have, long need, string what)
    {
        if (p != 0 && have >= need) return;
        CudaAdmission.EnsureFits($"Inkling 2 {what} ({need / 1048576.0:F1} MiB)", need, releasedBytes: have);
        if (p != 0) { _stream.Synchronize(); CudaDriverApi.cuMemFree_v2(p); _allocs.Remove(p); _scratchBytes -= have; }
        p = Alloc(need); have = need; _scratchBytes += need;
    }

    private nint LoraRouterScratch() => _rDelta;
    private nint LoraGuScratch() => _guDelta;
    private nint LoraDownScratch() => _dDelta;

    private void DisposeLora()
    {
        _lora = null;
        _loraCached?.Dispose();
        _loraCached = null;
        _loraValidated = null;
    }

    // ───────────────────────────── site lookup ─────────────────────────────

    private static bool SiteMatches(string site, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? site.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : site == pattern);

    /// <summary>The layer the adapter is consulted at for this visit, or -1 when the (mutated) site is skipped. Production: always the physical layer (<paramref name="slotIx"/> is only the cache slot of this visit).</summary>
    private int LoraLayerKey(int slotIx, int ip, string site)
    {
        switch (Mutant)
        {
            case CudaInkling2Mutant.LoraSkipSite: return SiteMatches(site, LoraMutantSite) ? -1 : ip;
            case CudaInkling2Mutant.LoraSlotKeyed: return slotIx;
            case CudaInkling2Mutant.LoraWrongLayer: return (ip + 2) % _nPhys;
            case CudaInkling2Mutant.LoraPass0Only: return slotIx >= _nPhys ? -1 : ip;
            default: return ip;
        }
    }

    /// <summary>True when the active adapter has the dense site <paramref name="site"/> on this visit's layer.</summary>
    private bool LoraHasDense(int slotIx, int ip, string site)
    {
        if (_lora is null) return false;
        int layer = LoraLayerKey(slotIx, ip, site);
        return layer >= 0 && layer < _nPhys && _lora.Weights.TryGet(layer, site, out _, out _, out _, out _);
    }

    /// <summary>
    /// Dense site: <c>y[t, :] += (alpha / rank) A (B x[t, :])</c> for the <paramref name="rows"/> rows of <paramref name="x"/> ([rows, inDim], F16). No-op when there is no adapter or it has no entry for
    /// (<paramref name="ip"/>, <paramref name="site"/>).
    /// </summary>
    private void LoraDense(int slotIx, int ip, string site, nint x, nint y, int rows, int inDim, int outDim)
    {
        if (_lora is null) return;
        int layer = LoraLayerKey(slotIx, ip, site);
        if (layer < 0 || layer >= _nPhys || !_lora.Weights.TryGet(layer, site, out nint a, out nint b, out int inD, out int outD)) return;
        if (inD != inDim || outD != outDim)
            throw new InvalidOperationException($"LoRA site '{site}' of layer {layer}: factor shape {inD}x{outD} differs from the base projection {inDim}x{outDim} (admission should have refused it).");
        float scale = Mutant == CudaInkling2Mutant.LoraDropScale ? 1f : _lora.Scale;
        _k.LoraDense(x, b, a, _loraTmp, y, rows, inDim, outDim, _lora.Rank, scale, TmpBf16, _stream.Handle);
        LoraDenseLaunches += 2;
    }

    /// <summary>The expert pointer tables of (this visit's layer, projection <paramref name="kind"/>); false when the adapter adapts no expert of that kind on the layer (or a mutant skips it).</summary>
    private bool LoraExpertGroup(int slotIx, int ip, string kind, out nint aTab, out nint bTab)
    {
        aTab = bTab = 0;
        if (_lora is null) return false;
        int layer = LoraLayerKey(slotIx, ip, "mlp.experts.*." + kind);
        if (layer < 0 || layer >= _nPhys) return false;
        int k = kind switch { "gate_proj" => 0, "up_proj" => 1, _ => 2 };
        aTab = _lora.ATab[layer, k]; bTab = _lora.BTab[layer, k];
        return aTab != 0;
    }

    /// <summary>
    /// Expert group: for each of the <paramref name="rows"/> (token, slot) rows the routed expert (<c>_sel</c>) picks its factors; <c>y[row, yOff + m] = (alpha / rank) A_e (B_e x[row / xDiv])</c>, exactly zero for an
    /// expert the adapter does not target (a null table zero-fills the half of a fused row whose projection the adapter does not adapt).
    /// </summary>
    private void LoraExpert(nint bTab, nint aTab, nint x, nint y, int rows, int inDim, int outDim, int xDiv, int yStride, int yOff)
    {
        _k.LoraIndexed(x, _sel, bTab, aTab, _loraTmp, y, rows, inDim, outDim, _lora!.Rank, Mutant == CudaInkling2Mutant.LoraDropScale ? 1f : _lora.Scale, xDiv, yStride, yOff, TmpBf16, _stream.Handle);
        LoraExpertLaunches += 2;
    }
}
