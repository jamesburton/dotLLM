using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>Receives the routed-expert selection <c>sel[T, topk]</c> of one layer right after its router ran (test seam: selections are asserted identical before logits are compared).</summary>
internal delegate void OlalaVkSelectionSink(int layer, uint[] selection, int tokens, int topk);

/// <summary>Deliberately wrong LoRA implementations of <see cref="VulkanOlalaTransformerModel"/> that prove the tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
internal enum VulkanOlalaLoraMutant
{
    /// <summary>The real implementation.</summary>
    None,
    /// <summary>The site(s) named by <see cref="VulkanOlalaTransformerModel.LoraMutantSite"/> are skipped (a trailing <c>*</c> matches a prefix).</summary>
    SkipSite,
    /// <summary>The factors of the next layer of the same kind (M or V) are applied.</summary>
    WrongLayer,
    /// <summary>The router delta reaches only the routing weights: the top-k selection is made on the base scores.</summary>
    RouterDeltaAfterTopK,
    /// <summary>The shared and routed up deltas join after the ReLU^2 instead of before it.</summary>
    UpDeltaAfterActivation,
    /// <summary>The routed-expert down delta is added without its routing weight (weight 1).</summary>
    DownDeltaUnweighted,
    /// <summary>Each routed expert gets the factors of expert <c>(e + 1) % E</c>.</summary>
    WrongExpert,
}

/// <summary>
/// Runtime LoRA on the Vulkan Olala forward (#2166, epic #2143), on the shared site contract <see cref="OlalaLoraSites"/>: every linear projection, including the F32 router,
/// the latent projections, the shared expert and the routed experts. Never merged into the weights; quantized weights stay quantized.
/// </summary>
/// <remarks>
/// <para><b>Kernels.</b> Factors are resident as F16 (BF16 / F32 by <c>DOTLLM_VK_LORA_FACTORS</c>) with <c>alpha / rank</c> folded into <c>B</c>, widened in registers, F32 accumulate.
/// A dense site is two dispatches recorded right after its base projection: <c>olala_lora_b</c> (<c>tmp = B x</c>, x = the stored BF16 activation read in place) and
/// <c>olala_lora_a</c> (<c>y += A tmp</c> on the stored BF16 output, in place). The stage-1 <c>tmp[rows, rank]</c> is BF16 by default (<c>DOTLLM_LORA_TMP=f32</c> opts into F32), never F16.
/// Any rank: stage 1 tiles the rank axis by 8 per workgroup, stage 2 loops over it.</para>
/// <para><b>Fused kernels.</b> Three kernels consume their projection inside the kernel, so an ADAPTED site switches to a variant (an unadapted site keeps the fused kernel):
/// the router runs <c>olala_moe_route_lora</c>, which adds <c>A tmp</c> to the F32 logit in registers before the sigmoid, the selection bias and the top-k; the shared up runs its GEMV
/// without the fused ReLU^2 and stage 2 applies it after the delta; the routed up runs <c>olala_moe_up_preact</c> and the expert-indexed stage 2 adds the delta and applies ReLU^2 to every
/// (token, slot) row. The routed down delta is expert-indexed per (token, slot) and summed per token with the routing weight, like the expert output. Expert factors are packed one buffer
/// pair per (layer, up/down) with a <c>slotOf[expert]</c> table: one descriptor set per (layer, projection) however many experts are adapted.</para>
/// <para><b>Device features.</b> Every Olala kernel stores activations through 16-bit storage buffers, so <see cref="VulkanOlalaTransformerModel.BuildFromGguf(VulkanDevice, DotLLM.Models.Gguf.GgufFile, ModelConfig, string)"/>
/// refuses a device without <c>storageBuffer16BitAccess</c>; the delta kernels need nothing more (the factors and tmp are read as 32-bit words), so no fallback path is reachable or needed.</para>
/// <para><b>State.</b> The recurrent state and the K/V history are bound to the adapter that advanced them (<see cref="RecurrentAdapterBinding"/>): continuing a sequence under a different adapter
/// (or none) throws; a forward at position 0 starts a new sequence. A zero scale (<c>alpha = 0</c>) records no delta and keeps every fused kernel, so its logits are bit-identical to the base forward.</para>
/// </remarks>
public sealed unsafe partial class VulkanOlalaTransformerModel
{
    private ILoraAdapter? _loraValidated;
    private VulkanLoraAdapter? _loraStaged;
    private bool _loraOn;                       // true while recording a forward under a non-zero-scale adapter
    private VulkanDevice.Buffer? _loraTmp;
    private long _loraTmpBytes;
    private VulkanDevice.Buffer? _loraOnes;     // DownDeltaUnweighted mutant: routing weights of 1
    private readonly Dictionary<(int Layer, string Kind), VulkanDevice.Buffer> _loraWrongSlots = new();
    private readonly RecurrentAdapterBinding _binding = new();
    private (string[] Up, string[] Down)? _expertNames;

    private static readonly VulkanLoraAdapter.SitePolicy OlalaSites = new(
        proj => OlalaLoraSites.Classify(proj) != OlalaLoraSites.SiteKind.None && !OlalaLoraSites.TryParseExpertSite(proj, out _, out _),
        proj => OlalaLoraSites.TryParseExpertSite(proj, out int e, out bool up) ? (e, up ? "up" : "down") : null);

    /// <summary>Test seam (mutants), default none.</summary>
    internal VulkanOlalaLoraMutant LoraMutant { get; set; }

    /// <summary>Site name (or prefix ending in <c>*</c>) skipped by <see cref="VulkanOlalaLoraMutant.SkipSite"/>.</summary>
    internal string? LoraMutantSite { get; set; }

    /// <summary>Test seam: the factor storage format of the next upload (null = <c>DOTLLM_VK_LORA_FACTORS</c>, F16 by default).</summary>
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }

    /// <summary>Test seam: store the stage-1 tmp as F32 (true) or BF16 (false); null follows <c>DOTLLM_LORA_TMP</c> (BF16 by default).</summary>
    internal bool? LoraTmpF32Override { get; set; }

    /// <summary>Test seam: receives every layer's expert selection (null = off; setting it splits the forward into a submission per layer).</summary>
    internal OlalaVkSelectionSink? SelectionSink { get; set; }

    /// <summary>Device bytes of the staged adapter (factors, packed expert tables).</summary>
    internal long LoraDeviceBytes => _loraStaged?.DeviceBytes ?? 0;

    /// <summary>Delta dispatches recorded since construction: dense-site stages, router stage 1, expert stages (proof hooks: the hooks ran).</summary>
    internal long LoraDenseDispatches { get; private set; }
    internal long LoraRouterDispatches { get; private set; }
    internal long LoraExpertDispatches { get; private set; }

    private static bool? s_loraTmpF32Env;

    /// <summary>Unset or <c>bf16</c> is BF16 (false, the default), <c>f32</c> is F32 (true); anything else is an error rather than a silent default.</summary>
    internal static bool ParseLoraTmpEnv(string? v) => string.IsNullOrWhiteSpace(v) || v.Trim().Equals("bf16", StringComparison.OrdinalIgnoreCase) ? false
        : v.Trim().Equals("f32", StringComparison.OrdinalIgnoreCase) ? true
        : throw new ArgumentException($"DOTLLM_LORA_TMP='{v}' is not one of f32, bf16.");

    private bool LoraTmpF32 => LoraTmpF32Override ?? (s_loraTmpF32Env ??= ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (ReferenceEquals(adapter, _loraValidated)) return;
        OlalaLoraSites.Validate(adapter, nameof(VulkanOlalaTransformerModel), Config);
        _loraValidated = adapter;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState,
                           bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, adapter);

    /// <summary>Stages <paramref name="adapter"/> on the device unless it already is; the previous adapter is released only once the new one is up.</summary>
    private void StageAdapter(ILoraAdapter adapter)
    {
        var fmt = FactorFormatOverride ?? VulkanLoraAdapter.FormatFromEnvironment();
        if (_loraStaged is { } cur && ReferenceEquals(cur.Source, adapter) && cur.Format == fmt) return;
        var fresh = VulkanLoraAdapter.UploadAs(_device, adapter, fmt, packExperts: true, OlalaSites);
        // Every validated entry must have landed on the device: a dropped site would silently run the base projection.
        int uploaded = fresh.SiteCount, expected = 0, expertEntries = 0;
        foreach (var (_, proj, _, _) in adapter.EnumerateWeights()!)
        {
            if (OlalaLoraSites.TryParseExpertSite(proj, out _, out _)) expertEntries++; else expected++;
        }
        int packedSlots = 0;
        for (int l = 0; l < _layers.Length; l++)
            foreach (string kind in new[] { "up", "down" })
                if (fresh.GetExperts(l, kind) is { } pe) packedSlots += pe.Slots;
        if (uploaded != expected || packedSlots != expertEntries)
        {
            fresh.Dispose();
            throw new InvalidOperationException($"LoRA '{adapter.Name}': {uploaded} of {expected} dense sites and {packedSlots} of {expertEntries} expert sites reached the device; refusing to run a partial adapter.");
        }
        var old = _loraStaged;
        _loraStaged = fresh;
        old?.Dispose();
        foreach (var b in _loraWrongSlots.Values) b.Dispose();
        _loraWrongSlots.Clear();
        // A different adapter starts from empty descriptor caches (its buffers are new; the destroyed ones are evicted by the device's destroy log as well).
        foreach (var (key, k) in _kernels)
            if (key.StartsWith("lora", StringComparison.Ordinal)) k.InvalidateDescriptorCache();
    }

    /// <summary>Called by the forward once the adapter is admitted and the state bound: stages it and sizes the tmp scratch for one chunk.</summary>
    private void BeginLora(ILoraAdapter? adapter)
    {
        _loraOn = false;
        if (adapter is null || adapter.Alpha / adapter.Rank == 0f) return;   // zero scale: no delta is recorded and every fused kernel stays (bit-identical to the base forward)
        StageAdapter(adapter);
        int rows = _chunk * Math.Max(1, _topk);
        long words = LoraTmpF32 ? _loraStaged!.Rank : (_loraStaged!.Rank + 1) / 2;
        long need = Math.Max(16, (long)rows * words * 4);
        if (_loraTmp is null || _loraTmpBytes < need)
        {
            _loraTmp?.Dispose();
            _loraTmp = _device.AllocateDeviceLocal(need);
            _loraTmpBytes = need;
        }
        _loraOn = true;
    }

    private int LoraFmt => _loraStaged!.Format switch
    {
        VulkanLoraAdapter.FactorFormat.F16 => 0,
        VulkanLoraAdapter.FactorFormat.BF16 => 1,
        _ => 2,
    };

    private static bool SiteMatches(string site, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? site.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : site == pattern);

    private int LoraLayerKey(int layer)
    {
        if (LoraMutant != VulkanOlalaLoraMutant.WrongLayer) return layer;
        for (int d = 1; d < _layers.Length; d++)
        {
            int j = (layer + d) % _layers.Length;
            if (_layers[j].IsSsm == _layers[layer].IsSsm) return j;
        }
        return layer;
    }

    /// <summary>The device factors of (<paramref name="layer"/>, <paramref name="site"/>) when the active adapter targets it.</summary>
    private bool TryLoraSite(int layer, string site, int inDim, int outDim, out VulkanLoraAdapter.LayerBuffers lb)
    {
        lb = default;
        if (!_loraOn) return false;
        if (LoraMutant == VulkanOlalaLoraMutant.SkipSite && SiteMatches(site, LoraMutantSite)) return false;
        if (_loraStaged!.Get(LoraLayerKey(layer), site) is not { } b) return false;
        if (b.InputDim != inDim || b.OutputDim != outDim) return false;   // WrongLayer onto a layer whose site has other dimensions: skip rather than read past the factors
        lb = b;
        return true;
    }

    /// <summary>The packed expert factors of (<paramref name="layer"/>, up / down) when the active adapter targets any expert of it.</summary>
    private bool TryLoraExperts(int layer, bool up, out VulkanLoraAdapter.PackedExperts pe, out VulkanDevice.Buffer slotOf)
    {
        pe = default; slotOf = null!;
        if (!_loraOn) return false;
        var names = _expertNames ??= OlalaLoraSites.ExpertSiteNames(_experts);
        if (LoraMutant == VulkanOlalaLoraMutant.SkipSite && SiteMatches(up ? names.Up[0] : names.Down[0], LoraMutantSite)) return false;
        int key = LoraLayerKey(layer);
        string kind = up ? "up" : "down";
        if (_loraStaged!.GetExperts(key, kind) is not { } p) return false;
        pe = p;
        slotOf = p.SlotOf;
        if (LoraMutant == VulkanOlalaLoraMutant.WrongExpert)
        {
            if (!_loraWrongSlots.TryGetValue((key, kind), out var wrong))
            {
                int n = p.NumExperts > 0 ? _experts : 0;
                var host = new int[Math.Max(1, n)];
                for (int e = 0; e < n; e++) { int src = (e + 1) % n; host[e] = src < p.NumExperts ? p.HostSlotOf![src] : -1; }
                wrong = _device.AllocateDeviceLocal(host.Length * sizeof(int));
                using (var staging = _device.Allocate(host.Length * sizeof(int)))
                    _device.UploadToDeviceLocal(System.Runtime.InteropServices.MemoryMarshal.AsBytes(host.AsSpan()), staging, wrong);
                _loraWrongSlots[(key, kind)] = wrong;
            }
            slotOf = wrong;
            pe = pe with { NumExperts = _experts };
        }
        return true;
    }

    private uint RankGroups => (uint)((_loraStaged!.Rank + 7) / 8);

    /// <summary>Stage 1, <c>tmp[rows, rank] = B x</c>; <paramref name="mode"/> 0 dense, 1 expert up input (x row = p / topk), 2 expert down input (x row = p).</summary>
    private void LoraStage1(VulkanDevice.Buffer x, VulkanDevice.Buffer b, int rows, int inDim, int mode, VulkanDevice.Buffer? sel = null, VulkanDevice.Buffer? slotOf = null, int numExperts = 0)
    {
        uint tmpF32 = LoraTmpF32 ? 1u : 0u;
        var k = Kernel($"lorab|{mode}|{tmpF32}", "olala_lora_b", 5, 6, tmpF32, (uint)mode);
        Run(k, 1u << 2, [(uint)inDim, (uint)_loraStaged!.Rank, (uint)rows, (uint)_topk, (uint)numExperts, (uint)LoraFmt], RankGroups, (uint)rows, 1,
            x, b, _loraTmp!, sel ?? _dummy, slotOf ?? _dummy);
    }

    /// <summary>Stage 2, the delta into the stored output <paramref name="y"/>; <paramref name="mode"/> 0 dense, 1 expert rows, 2 expert routing-weighted per token; <paramref name="epi"/> 1 = ReLU^2.</summary>
    private void LoraStage2(VulkanDevice.Buffer a, VulkanDevice.Buffer y, int rows, int outDim, int mode, int epi, VulkanDevice.Buffer? sel = null, VulkanDevice.Buffer? slotOf = null,
                            VulkanDevice.Buffer? selW = null, int numExperts = 0)
    {
        uint tmpF32 = LoraTmpF32 ? 1u : 0u;
        var k = Kernel($"loraa|{mode}|{epi}|{tmpF32}", "olala_lora_a", 6, 6, tmpF32, (uint)mode, (uint)epi);
        Run(k, 1u << 2, [(uint)outDim, (uint)_loraStaged!.Rank, (uint)rows, (uint)_topk, (uint)numExperts, (uint)LoraFmt], (uint)((outDim + 63) / 64), (uint)rows, 1,
            _loraTmp!, a, y, sel ?? _dummy, slotOf ?? _dummy, selW ?? _dummy);
    }

    /// <summary>Adds the delta of (layer, site) to <paramref name="y"/> when the adapter targets it (<paramref name="epi"/> 1 applies ReLU^2 after the delta); false when it does not.</summary>
    private bool LoraDense(int layer, string site, Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T, int epi = 0)
    {
        if (!TryLoraSite(layer, site, w.In, w.Out, out var lb)) return false;
        LoraStage1(x, lb.B, T, w.In, 0);
        LoraStage2(lb.A, y, T, w.Out, 0, epi);
        LoraDenseDispatches += 2;
        return true;
    }

    /// <summary>The routing weights of 1 the <see cref="VulkanOlalaLoraMutant.DownDeltaUnweighted"/> mutant uses.</summary>
    private VulkanDevice.Buffer OnesSelW()
    {
        if (_loraOnes is not null) return _loraOnes;
        int n = _chunk * _topk;
        var bytes = new byte[Math.Max(16, ((n * _actBytes) + 3) / 4 * 4)];
        for (int i = 0; i < n; i++)
        {
            if (_actBytes == 4) BitConverter.TryWriteBytes(bytes.AsSpan(i * 4, 4), 1f);
            else BitConverter.TryWriteBytes(bytes.AsSpan(i * 2, 2), (ushort)0x3F80);   // BF16 1.0
        }
        _loraOnes = _device.AllocateDeviceLocal(bytes.Length);
        using (var staging = _device.Allocate(bytes.Length)) _device.UploadToDeviceLocal(bytes, staging, _loraOnes);
        return _loraOnes;
    }

    private void EmitSelection(int layer, int T)
    {
        if (SelectionSink is null) return;
        Flush();
        var raw = new float[Math.Max(4, T * _topk)];
        _device.Download(_sel, raw.AsSpan(0, T * _topk));
        var sel = new uint[T * _topk];
        for (int i = 0; i < sel.Length; i++) sel[i] = BitConverter.SingleToUInt32Bits(raw[i]);
        SelectionSink(layer, sel, T, _topk);
    }

    private void DisposeLora()
    {
        _loraStaged?.Dispose(); _loraStaged = null;
        _loraTmp?.Dispose(); _loraTmp = null;
        _loraOnes?.Dispose(); _loraOnes = null;
        foreach (var b in _loraWrongSlots.Values) b.Dispose();
        _loraWrongSlots.Clear();
    }
}
