using DotLLM.Core.Lora;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA state shared by the Vulkan embedding encoders (<see cref="VulkanBertEncoderModel"/>, <see cref="VulkanGemmaEmbeddingModel"/>; #2163): the device-resident factors of the
/// adapter active for the current forward, the stage-1 scratch, and the fused F16-activation delta (<see cref="LoraDeltaF16ActKernel"/>) recorded into the encoder's command buffer
/// right after the base projection's GEMM. Adapters are never merged into the weights and the (Q8_0 / F16 / F32) base weights are never expanded; the factors are 16-bit
/// (F16 by default, <c>DOTLLM_VK_LORA_FACTORS</c> = f16 | bf16) with <c>alpha / rank</c> folded into <c>B</c>; the stage-1 tmp is BF16 by default
/// (<c>DOTLLM_LORA_TMP</c> = bf16 | f32; BF16 needs the device's <c>storageBuffer16BitAccess</c>, otherwise F32). There is no rank cap.
/// </summary>
internal sealed class EncoderLoraVk : IDisposable
{
    /// <summary>Test seam: a deliberate defect applied to the adapter hooks (default none); each must make the adapter tests fail.</summary>
    internal enum Mutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Drops the q / k / v deltas.</summary>
        SkipQkv,
        /// <summary>Drops the attention output projection delta.</summary>
        SkipOutProj,
        /// <summary>Drops every FFN delta (gate, up, down).</summary>
        SkipFfn,
        /// <summary>Applies the delta of the neighbouring layer (<c>layer ^ 1</c>).</summary>
        WrongLayer,
        /// <summary>Applies the k_proj factors where q_proj is called for (and vice versa): a wrong-site hook.</summary>
        SwapQk,
    }

    private readonly VulkanDevice _device;
    private readonly string _spvDir;
    private readonly int _numLayers;
    private VulkanLoraAdapterCache? _cache;
    private readonly LoraDeltaF16ActKernel?[] _kernels = new LoraDeltaF16ActKernel?[4];   // [factor format (F16, BF16)] x [tmp F32, BF16]
    private VulkanDevice.Buffer? _tmp;
    private long _tmpBytes;
    private ILoraAdapter? _cachesFor;
    private VulkanLoraAdapter? _current;
    private LoraDeltaF16ActKernel? _currentKernel;

    internal Mutant Mut { get; set; }

    /// <summary>Delta dispatch pairs recorded since creation (proof hook: the hooks ran).</summary>
    internal long SiteDispatches { get; private set; }

    /// <summary>Device bytes of the factors of the adapter last begun (reporting seam).</summary>
    internal long LastDeviceBytes { get; private set; }

    /// <summary>Test seam: factor format for the next adapter upload (null = <c>DOTLLM_VK_LORA_FACTORS</c>, F16).</summary>
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }

    /// <summary>Test seam: stage-1 tmp as BF16 (true) or F32 (false); null = <c>DOTLLM_LORA_TMP</c> (BF16 when the device allows).</summary>
    internal bool? TmpBf16Override { get; set; }

    internal EncoderLoraVk(VulkanDevice device, string spvDir, int numLayers)
    {
        _device = device; _spvDir = spvDir; _numLayers = numLayers;
    }

    private static bool? s_tmpEnv;

    private bool WantTmpBf16()
    {
        bool want = TmpBf16Override ?? (s_tmpEnv ??= ParseTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));
        return want && _device.NumericFeatures.StorageBuffer16BitAccess && LoraDeltaF16ActKernel.IsAvailable(_spvDir, tmpBf16: true);
    }

    /// <summary><c>DOTLLM_LORA_TMP</c>: unset / empty / bf16 = BF16 stage-1 tmp (the default), f32 = F32; anything else is an error.</summary>
    internal static bool ParseTmpEnv(string? v)
        => string.IsNullOrWhiteSpace(v) || v.Trim().Equals("bf16", StringComparison.OrdinalIgnoreCase) ? true
         : v.Trim().Equals("f32", StringComparison.OrdinalIgnoreCase) ? false
         : throw new ArgumentException($"DOTLLM_LORA_TMP='{v}' is not one of bf16, f32.");

    /// <summary>Refuses (at admission, not mid-forward) an adapter with more sites than one delta kernel's descriptor-set cache holds.</summary>
    internal static void RequireBudget(ILoraAdapter adapter, string modelName)
    {
        if (adapter.EnumerateWeights() is { } entries && entries.Count > DescriptorSetCache.Capacity)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}': {entries.Count} sites exceed the {DescriptorSetCache.Capacity} descriptor sets one Vulkan delta kernel can hold on {modelName}; the adapter is refused rather than failing mid-forward.");
    }

    private static readonly VulkanLoraAdapter.SiteContract s_contract = new(nameof(EncoderLoraVk), HostAppliedModelSites: true, ModelSiteDora: true);

    /// <summary>
    /// Makes <paramref name="adapter"/> the active adapter for the forward about to be recorded: uploads its factors (cached per adapter instance), picks the kernel variant, grows the
    /// stage-1 tmp to <paramref name="maxRows"/> rows, and starts the delta kernels' descriptor caches from empty when the adapter (or a re-created buffer) changed. A null adapter clears it.
    /// </summary>
    internal void Begin(ILoraAdapter? adapter, int maxRows)
    {
        if (adapter is null) { _current = null; _currentKernel = null; return; }
        var format = FactorFormatOverride ?? VulkanLoraAdapter.FormatFromEnvironment();
        if (format == VulkanLoraAdapter.FactorFormat.F32)
            throw new LoraNotSupportedException("The Vulkan encoders apply 16-bit LoRA factors only (DOTLLM_VK_LORA_FACTORS = f16 | bf16): the F32-factor control has no F16-activation delta kernel.");
        _cache ??= new VulkanLoraAdapterCache(_device);
        int before = _cache.Count;
        var vk = _cache.GetOrAdd(adapter, format, s_contract);   // the encoder's embedding site (and its DoRA g) is applied on the host row, not staged (#2333)
        bool tmp16 = WantTmpBf16();
        int ki = (int)format * 2 + (tmp16 ? 1 : 0);
        var kernel = _kernels[ki] ??= LoraDeltaF16ActKernel.Create(_device, _spvDir, (int)format, tmp16);
        LastDeviceBytes = vk.DeviceBytes;
        bool changed = _cache.Count != before;
        long need = kernel.TmpBytes(maxRows, vk.Rank);
        if (_tmp is null || _tmpBytes < need)
        {
            _tmp?.Dispose();
            _tmp = _device.AllocateDeviceLocal(need);
            _tmpBytes = need;
            changed = true;
        }
        // The caches hold sets keyed by buffer handles and never evict: a different adapter (or a recycled buffer) starts from empty caches.
        if (changed || !ReferenceEquals(_cachesFor, adapter))
        {
            foreach (var k in _kernels) k?.InvalidateDescriptorCache();
            _cachesFor = adapter;
        }
        _current = vk;
        _currentKernel = kernel;
    }

    /// <summary>Ends the adapter scope of a forward.</summary>
    internal void End() { _current = null; _currentKernel = null; }

    /// <summary>True while an adapter is active.</summary>
    internal bool Active => _current is not null;

    /// <summary>Descriptor sets cached by the delta kernels (test seam).</summary>
    internal int CachedSets => _kernels.Sum(k => k?.CachedSets ?? 0);

    /// <summary>
    /// Records the delta of (<paramref name="layer"/>, <paramref name="proj"/>) into <paramref name="y"/> (the F16 base projection output; the delta reads the F16 projection input
    /// <paramref name="x"/>) when the active adapter targets the site; a no-op otherwise. A leading barrier orders the base GEMM's write of <paramref name="y"/> before it, a trailing one
    /// orders the RMW of <paramref name="y"/> and the shared tmp scratch before the next dispatch.
    /// </summary>
    internal void Apply(nint cmd, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, int inputDim, int outputDim)
    {
        if (_current is not { } lora || _currentKernel is not { } kernel) return;
        switch (Mut)
        {
            case Mutant.SkipQkv when proj is "q_proj" or "k_proj" or "v_proj": return;
            case Mutant.SkipOutProj when proj == "o_proj": return;
            case Mutant.SkipFfn when proj is "gate_proj" or "up_proj" or "down_proj": return;
            case Mutant.WrongLayer: layer ^= 1; break;
            case Mutant.SwapQk when proj == "q_proj": proj = "k_proj"; break;
            case Mutant.SwapQk when proj == "k_proj": proj = "q_proj"; break;
        }
        if (lora.Get(layer, proj) is not { } w) return;
        if (w.InputDim != inputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException($"LoRA layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inputDim}x{outputDim}.");
        KernelSupport.ComputeToComputeBarrier(cmd);
        kernel.Record(cmd, x, w.B, w.A, y, _tmp!, rows, inputDim, outputDim, w.Rank);
        KernelSupport.ComputeToComputeBarrier(cmd);
        SiteDispatches++;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var k in _kernels) k?.Dispose();
        _tmp?.Dispose();
        _cache?.Dispose();
    }
}
