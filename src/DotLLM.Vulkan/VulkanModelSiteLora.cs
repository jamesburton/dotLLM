using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>Deliberately wrong model-site LoRA applications that prove the tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only; <c>None</c> in production.</summary>
internal enum ModelSiteLoraMutant
{
    /// <summary>The real behaviour.</summary>
    None,
    /// <summary>The embedding delta is not applied.</summary>
    DropEmbedding,
    /// <summary>The LM-head delta is not applied.</summary>
    DropHead,
    /// <summary>The embedding gather reads the column of token <c>(id + 1) % vocab</c>.</summary>
    EmbeddingTokenPlusOne,
    /// <summary>The embedding gather uses the wrong stride (<c>r * rank + tok</c>, the row-major reading of the factor instead of the column gather).</summary>
    EmbeddingWrongStride,
    /// <summary>The embedding delta is applied twice (a scale of 2).</summary>
    EmbeddingDoubled,
    /// <summary>The head delta is applied twice (a scale of 2).</summary>
    HeadDoubled,
    /// <summary>DoRA: the per-feature scale <c>g</c> is not applied (the site runs as plain LoRA).</summary>
    DoraDropG,
    /// <summary>DoRA: <c>g</c> is read one feature off (<c>g[(c + 1) % n]</c>), the wrong axis alignment.</summary>
    DoraShiftedG,
    /// <summary>The pre-fix behaviour: the helper resets its descriptor caches when a bound buffer differs from the previous call, MID-recording (frees sets recorded dispatches still use).</summary>
    ResetCachesMidRecording,
}

/// <summary>What the Vulkan hosts that apply DoRA at the model-level sites (#2333 phase 2) declare to <see cref="LoraModelSites.Require"/> and <see cref="LoraDora.RequireNoLayerSiteDora"/>.</summary>
internal static class VulkanModelSiteSupport
{
    /// <summary>Embedding + LM head, with the DoRA scale applied at both.</summary>
    internal static readonly ModelSiteSupport BothDora = new(true, true, Dora: true);

    /// <summary>Embedding only (an encoder, an embedding-extraction entry), with the DoRA scale applied.</summary>
    internal static readonly ModelSiteSupport EmbeddingOnlyDora = new(true, false, Dora: true);
}

/// <summary>A host-readable base table of a model-level site: <c>[vocab, hidden]</c> row-major, kept alive by the loaded weights (the GGUF / safetensors mapping).</summary>
/// <param name="Ptr">Pointer to the table.</param>
/// <param name="Qt">Storage type of the table.</param>
/// <param name="Vocab">Vocabulary size (rows).</param>
/// <param name="Hidden">Hidden size (columns).</param>
internal readonly record struct ModelSiteTable(nint Ptr, QuantizationType Qt, int Vocab, int Hidden);

/// <summary>Order mutants of a host whose embedding is scaled (Gemma): where the embedding delta joins. Test-only.</summary>
internal enum ModelSiteLoraMutantOrder { None, EmbeddingAfterScale }

/// <summary>
/// The two MODEL-level LoRA sites on Vulkan (embedding lookup and LM head, #2333): one helper every host with an F32 residual stream and F32 logits shares, so the
/// semantics are written once. Pure device work over the factors <see cref="VulkanLoraAdapter"/> already staged under <see cref="LoraAdapter.ModelLayerIndex"/> (the uploader
/// stages every enumerated entry; <c>alpha / rank</c> is folded into B at upload, the factor format is the host's).
/// </summary>
/// <remarks>
/// <para><b>Embedding</b>: <c>hidden[t] += A * B[:, token_t]</c>. Stage 1 is the column gather <c>lora_embed_gather</c> (an exact copy of the factor into an F32 tmp,
/// never the BF16 tmp of the linear sites); stage 2 is the existing <c>lora_delta_gemv_fused_*</c> A stage (F32 accumulate, in place on the residual stream). The caller records
/// it right after the base gather and BEFORE any embedding scale. Nothing is merged: no vocab-wide copy exists.</para>
/// <para><b>Head</b>: <c>logits += A (B x)</c> on the final-normed rows, recorded right after the base head matmul and before any host-side soft-cap / divisor; the existing fused
/// two-dispatch delta with an F32 tmp. Any rank: the tmp is <c>[rows, rank]</c> and both stages loop over the rank.</para>
/// <para><b>Scratch</b>: this helper owns its F32 tmp (<c>rows x max site rank x 4 B</c>), grown by <see cref="Prepare"/> BEFORE recording starts (a growth during recording would free a
/// buffer already named by recorded commands), admitted against free device memory like every other LoRA allocation. It never inflates the hosts' shared <c>LoraDelta</c> scratch.</para>
/// <para><b>Scale 0</b> (a site's own effective scale) records nothing for that site: the output is bit-identical to the base forward.</para>
/// </remarks>
internal sealed class VulkanModelSiteLora : IDisposable
{
    private readonly VulkanDevice _device;
    private readonly string _spvDir;
    private readonly Dictionary<int, LoraDeltaGemvFusedF32Kernel> _kernels = new();   // by factor format, F32 tmp
    private VulkanModule? _gatherModule;
    private ComputePipeline? _gatherPipeline;
    private nint _gatherPool;
    private DescriptorSetCache? _gatherCache;
    private VulkanDevice.Buffer? _tmp;
    private long _tmpBytes;
    private VulkanDevice.Buffer? _tokens;
    private long _tokensBytes;
    private (nint Hidden, nint X, nint Y, nint Tmp, nint Tok, VulkanLoraAdapter? Lora) _seen;
    private VulkanModule? _scaleModule;
    private ComputePipeline? _scalePipeline;
    private nint _scalePoolEmb, _scalePoolHead;
    private DescriptorSetCache? _scaleCacheEmb, _scaleCacheHead;   // one per site: a reset on a changed target must never free a set an earlier, still-unsubmitted dispatch of the same command buffer uses
    private readonly Dictionary<string, (VulkanLoraAdapter Lora, VulkanDevice.Buffer G)> _g = new();
    private readonly Dictionary<string, (VulkanLoraAdapter Lora, float[] G)> _gHost = new();   // test inspection

    /// <summary>The host-readable base tables DoRA's <c>g</c> is computed from (<c>true</c> = the embedding table, <c>false</c> = the LM-head weight; a tied head returns the embedding table), or null when the host has not supplied them (a DoRA site is then refused by name, never run as plain LoRA).</summary>
    internal Func<bool, ModelSiteTable?>? TableProvider { get; set; }

    /// <summary>For a base table that is not a row-addressable GGUF tensor (the Neutrino-2 tiered vocabulary): a streaming row decoder (<c>true</c> = embedding rows, <c>false</c> = LM-head rows), consulted when <see cref="TableProvider"/> returns null. No dense copy is ever built.</summary>
    internal Func<bool, (ModelSiteDora.RowReader Read, int Vocab, int Hidden)?>? RowProvider { get; set; }

    /// <summary>DoRA <c>g</c> applications recorded (embedding, head): a proof hook.</summary>
    internal (long Embedding, long Head) AppliedDora => (_doraEmb, _doraHead);
    private long _doraEmb, _doraHead;

    /// <summary>The last host-side <c>g</c> computed for <paramref name="site"/> (test inspection), or null.</summary>
    internal float[]? LastG(string site) => _gHost.TryGetValue(site, out var e) ? e.G : null;
    private bool _disposed;

    /// <summary>Proof hook: descriptor-cache resets done while a command buffer was being recorded. Always 0 in production (only <see cref="ModelSiteLoraMutant.ResetCachesMidRecording"/> does it).</summary>
    internal long MidRecordingResets { get; private set; }

    /// <summary>Test seam (mutants); never set in production.</summary>
    internal ModelSiteLoraMutant Mutant { get; set; }

    /// <summary>Delta dispatch chains recorded (embedding + head), a proof hook: a site that silently did not run shows as a short count.</summary>
    internal long AppliedEmbedding { get; private set; }

    /// <inheritdoc cref="AppliedEmbedding"/>
    internal long AppliedHead { get; private set; }

    /// <summary>Creates the helper for <paramref name="device"/>; kernels are created lazily from <paramref name="spvDir"/>.</summary>
    public VulkanModelSiteLora(VulkanDevice device, string spvDir)
    {
        _device = device ?? throw new ArgumentNullException(nameof(device));
        _spvDir = spvDir ?? throw new ArgumentNullException(nameof(spvDir));
    }

    /// <summary>The staged embedding site of <paramref name="lora"/> whose own scale is non-zero, or null.</summary>
    internal static VulkanLoraAdapter.LayerBuffers? ActiveEmbedding(VulkanLoraAdapter? lora) => Active(lora, LoraAdapter.EmbedTokensSite);

    /// <summary>The staged LM-head site of <paramref name="lora"/> whose own scale is non-zero, or null.</summary>
    internal static VulkanLoraAdapter.LayerBuffers? ActiveHead(VulkanLoraAdapter? lora) => Active(lora, LoraAdapter.LmHeadSite);

    private static VulkanLoraAdapter.LayerBuffers? Active(VulkanLoraAdapter? lora, string site)
    {
        if (lora is null || !lora.Has(LoraAdapter.ModelLayerIndex, site)) return null;
        var w = lora.Source.GetLayerWeights(LoraAdapter.ModelLayerIndex, site);
        if (w is { } lw && lora.Source.ScaleFor(in lw) == 0f && !lw.HasMagnitude) return null;   // this site's own scale is zero and it has no DoRA magnitude: nothing to do (bit-identical to base)
        return lora.Get(LoraAdapter.ModelLayerIndex, site);
    }

    /// <summary>True when the site's own scale is non-zero (the LoRA delta contributes; a DoRA site at scale 0 still rescales by <c>g</c>, per peft).</summary>
    private static bool DeltaActive(VulkanLoraAdapter lora, string site)
        => lora.Source.GetLayerWeights(LoraAdapter.ModelLayerIndex, site) is { } lw && lora.Source.ScaleFor(in lw) != 0f;

    /// <summary>True when <paramref name="site"/> of <paramref name="lora"/> carries a DoRA magnitude vector.</summary>
    internal static bool HasMagnitude(VulkanLoraAdapter? lora, string site)
        => lora is not null && lora.Source.GetLayerWeights(LoraAdapter.ModelLayerIndex, site) is { HasMagnitude: true };

    /// <summary>True when <paramref name="lora"/> stages a model-level site that adds something (a host's "no layer sites, run the base" shortcut must not fire for it).</summary>
    internal static bool AnyActive(VulkanLoraAdapter? lora) => ActiveEmbedding(lora) is not null || ActiveHead(lora) is not null;

    /// <summary>
    /// Sizes the helper's tmp for <paramref name="rows"/> rows of <paramref name="lora"/>'s model sites (embedding rows and head rows both fit in <c>rows</c>). Call BEFORE recording starts:
    /// growth allocates the new buffer before releasing the old one and is admitted against free device memory (a typed admission exception).
    /// </summary>
    public void Prepare(VulkanLoraAdapter lora, int rows)
    {
        ArgumentNullException.ThrowIfNull(lora);
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        PrepareDora(lora);   // g for every DoRA site: computed on the host once per staged adapter, before anything is recorded
        int rank = 0;
        if (ActiveEmbedding(lora) is { } e && DeltaActive(lora, LoraAdapter.EmbedTokensSite)) rank = Math.Max(rank, e.Rank);
        if (ActiveHead(lora) is { } h && DeltaActive(lora, LoraAdapter.LmHeadSite)) rank = Math.Max(rank, h.Rank);
        if (rank == 0) return;
        long need = (long)rows * rank * sizeof(float);
        if (_tmp is null || _tmpBytes < need)
        {
            VulkanLoraAdmission.EnsureFits(_device, $"model-site LoRA stage-1 scratch ({rows} rows x rank {rank})", need);
            var grown = _device.AllocateDeviceLocal(need);
            _tmp?.Dispose();
            _tmp = grown;
            _tmpBytes = need;
            InvalidateDescriptorCaches();
        }
    }

    /// <summary>
    /// Computes (once per staged adapter and site) the DoRA <c>g</c> of each site with a magnitude vector from the host base table, range-checks it, packs it F16 and uploads it.
    /// Refuses by name when the host supplied no table or the table type is not row-decodable (<see cref="ModelSiteDora"/>): never plain LoRA.
    /// </summary>
    internal unsafe void PrepareDora(VulkanLoraAdapter lora)
    {
        foreach (string site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        {
            if (!HasMagnitude(lora, site)) continue;
            if (_g.TryGetValue(site, out var have) && ReferenceEquals(have.Lora, lora)) continue;
            bool isEmb = site == LoraAdapter.EmbedTokensSite;
            float[] g;
            if (TableProvider?.Invoke(isEmb) is { } table) g = ModelSiteDora.ComputeG(lora.Source, site, table.Ptr, table.Qt, table.Vocab, table.Hidden);
            else if (RowProvider?.Invoke(isEmb) is { } rows) g = ModelSiteDora.ComputeG(lora.Source, site, rows.Read, rows.Vocab, rows.Hidden);
            else throw new LoraNotSupportedException($"LoRA adapter '{lora.Source.Name}': the '{site}' site carries a DoRA magnitude, and this model has no host-readable base table to compute its scale from; refused rather than run as plain LoRA.");
            var packed = new Half[(g.Length + 1) & ~1];
            for (int i = 0; i < g.Length; i++) packed[i] = (Half)g[i];
            long bytes = Math.Max(256, packed.Length * 2L);
            VulkanLoraAdmission.EnsureFits(_device, $"model-site DoRA g ({site}, {g.Length} features)", bytes);
            var buf = _device.Allocate(bytes);
            _device.Upload(MemoryMarshal.AsBytes(packed.AsSpan()), buf);
            if (_g.TryGetValue(site, out var old)) old.G.Dispose();
            _g[site] = (lora, buf);
            _gHost[site] = (lora, g);
            _scaleCacheEmb?.Reset(); _scaleCacheHead?.Reset();
        }
    }

    /// <summary>The prepared F16 <c>g</c> buffer of <paramref name="site"/> (after <see cref="PrepareDora"/>), or null when the site has no magnitude.</summary>
    internal VulkanDevice.Buffer? GBuffer(VulkanLoraAdapter lora, string site)
        => _g.TryGetValue(site, out var e) && ReferenceEquals(e.Lora, lora) ? e.G : null;

    private unsafe void EnsureScale()
    {
        if (_scalePipeline is not null) return;
        string path = Path.Combine(_spvDir, "lora_dora_scale.spv");
        if (!File.Exists(path))
            throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Compile native/vulkan/shaders/lora_dora_scale.comp (glslc) into native/vulkan/spv.");
        _scaleModule = VulkanModule.LoadFromFile(_device, path);
        Span<VkDescriptorBinding> b = stackalloc VkDescriptorBinding[2];
        b[0] = new VkDescriptorBinding(0); b[1] = new VkDescriptorBinding(1);
        _scalePipeline = _scaleModule.CreateComputePipeline("main", b, pushConstantBytes: 4 * sizeof(uint));
        _scalePoolEmb = KernelSupport.CreateDescriptorPool(_device, buffersPerSet: 2);
        _scalePoolHead = KernelSupport.CreateDescriptorPool(_device, buffersPerSet: 2);   // a pool per cache: Reset() bulk-frees its pool
        _scaleCacheEmb = new DescriptorSetCache(_device, _scalePoolEmb, _scalePipeline, buffersPerSet: 2);
        _scaleCacheHead = new DescriptorSetCache(_device, _scalePoolHead, _scalePipeline, buffersPerSet: 2);
    }

    /// <summary>Records <c>y[r, c] *= g[c]</c> over <paramref name="rows"/> x <paramref name="cols"/> F32 for <paramref name="site"/>'s DoRA scale (after the delta, in the same command buffer). A site without a magnitude records nothing.</summary>
    internal unsafe void ApplyG(nint cmdBuf, VulkanLoraAdapter lora, string site, VulkanDevice.Buffer y, int rows, int cols)
    {
        if (!HasMagnitude(lora, site) || Mutant == ModelSiteLoraMutant.DoraDropG || rows <= 0) return;
        var g = _g.TryGetValue(site, out var e) && ReferenceEquals(e.Lora, lora) ? e.G : throw new InvalidOperationException("The DoRA scale was not prepared (VulkanModelSiteLora.Prepare).");
        EnsureScale();
        bool emb = site == LoraAdapter.EmbedTokensSite;
        var cache = emb ? _scaleCacheEmb! : _scaleCacheHead!;
        // No Reset here: this runs while the command buffer is being recorded, and vkResetDescriptorPool would free sets still used by dispatches already recorded (silent corruption). A recycled
        // buffer handle is evicted by the cache itself (the device's destroy epoch).
        if (emb) KernelSupport.ComputeTransferFullBarrier(cmdBuf);   // the base gather may be a copy (transfer) that wrote these rows (the scale-0 path has no delta barrier before this)
        else KernelSupport.ComputeToComputeBarrier(cmdBuf);   // the base logits and the delta are final
        Span<nint> bufs = stackalloc nint[2] { g.Handle, y.Handle };
        nint set = cache.GetOrCreate(bufs);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _scalePipeline!.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _scalePipeline.Layout, 0, 1, set, 0, 0);
        Span<uint> pc = stackalloc uint[4] { (uint)rows, (uint)cols, Mutant == ModelSiteLoraMutant.DoraShiftedG ? 1u : 0u, 0 };
        fixed (uint* p = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _scalePipeline.Layout, VkShaderStageFlags.Compute, 0, 4 * sizeof(uint), (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)(((long)rows * cols + 255) / 256), 1, 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (site == LoraAdapter.EmbedTokensSite) _doraEmb++; else _doraHead++;
    }

    /// <summary>Drops every cached descriptor set (a buffer a set names was reallocated or freed).</summary>
    public void InvalidateDescriptorCaches()
    {
        foreach (var k in _kernels.Values) k.InvalidateDescriptorCache();
        _gatherCache?.Reset();
        _scaleCacheEmb?.Reset(); _scaleCacheHead?.Reset();
        _seen = default;
    }

    /// <summary>
    /// Records which buffers a dispatch binds, for the proof hooks only. It must NOT reset any descriptor cache: it runs while the command buffer is being recorded, and a bulk pool reset frees sets
    /// still referenced by dispatches already recorded in it (silent corruption, the intermittent qwen4exp failure of #2333). A recycled VkBuffer handle value is evicted by the cache itself
    /// (<c>DescriptorSetCache</c> evicts on the device's destroy epoch); a re-staged adapter or a grown tmp resets the caches in <see cref="Prepare"/>, before anything is recorded.
    /// </summary>
    private void NoteBindings(VulkanLoraAdapter lora, nint hidden, nint x, nint y, nint tok)
    {
        if (Mutant == ModelSiteLoraMutant.ResetCachesMidRecording && (!ReferenceEquals(_seen.Lora, lora) || (hidden != 0 && _seen.Hidden != 0 && _seen.Hidden != hidden) || (x != 0 && _seen.X != 0 && _seen.X != x) || (y != 0 && _seen.Y != 0 && _seen.Y != y)))
        {
            foreach (var k in _kernels.Values) k.InvalidateDescriptorCache();
            _gatherCache?.Reset();
            MidRecordingResets++;
        }
        _seen = (hidden != 0 ? hidden : _seen.Hidden, x != 0 ? x : _seen.X, y != 0 ? y : _seen.Y, _tmp?.Handle ?? 0, tok != 0 ? tok : _seen.Tok, lora);
    }

    private LoraDeltaGemvFusedF32Kernel Kernel(VulkanLoraAdapter.FactorFormat f)
    {
        int key = (int)f;
        if (_kernels.TryGetValue(key, out var k)) return k;
        k = LoraDeltaGemvFusedF32Kernel.Create(_device, _spvDir, key, tmpBf16: false);   // F32 tmp always: the gather is an exact copy and the head tmp is small
        _kernels[key] = k;
        return k;
    }

    private unsafe void EnsureGather()
    {
        if (_gatherPipeline is not null) return;
        string path = Path.Combine(_spvDir, "lora_embed_gather.spv");
        if (!File.Exists(path))
            throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Rebuild the project (glslc compiles native/vulkan/shaders/lora_embed_gather.comp).");
        _gatherModule = VulkanModule.LoadFromFile(_device, path);
        Span<VkDescriptorBinding> b = stackalloc VkDescriptorBinding[3];
        b[0] = new VkDescriptorBinding(0); b[1] = new VkDescriptorBinding(1); b[2] = new VkDescriptorBinding(2);
        _gatherPipeline = _gatherModule.CreateComputePipeline("main", b, pushConstantBytes: 4 * sizeof(uint));
        _gatherPool = KernelSupport.CreateDescriptorPool(_device, buffersPerSet: 3);
        _gatherCache = new DescriptorSetCache(_device, _gatherPool, _gatherPipeline, buffersPerSet: 3);
    }

    /// <summary>
    /// Records the embedding delta for <paramref name="tokenIds"/> onto the first <c>tokenIds.Length</c> rows of the F32 residual stream <paramref name="hidden"/>: call it right after the
    /// base gather (and its barrier) and BEFORE any embedding scale. Returns false (records nothing) when the adapter has no active embedding site.
    /// </summary>
    /// <param name="cmdBuf">Command buffer being recorded.</param>
    /// <param name="lora">The staged adapter.</param>
    /// <param name="tokenIds">The token ids of the rows (already range-checked by the host).</param>
    /// <param name="hidden">F32 <c>[rows, hidden]</c> residual stream holding the base embedding rows.</param>
    /// <param name="vocab">Vocabulary size of the base model.</param>
    /// <param name="hiddenSize">Hidden size of the base model.</param>
    public unsafe bool ApplyEmbedding(nint cmdBuf, VulkanLoraAdapter lora, ReadOnlySpan<int> tokenIds, VulkanDevice.Buffer hidden, int vocab, int hiddenSize)
    {
        if (Mutant == ModelSiteLoraMutant.DropEmbedding) return false;
        if (ActiveEmbedding(lora) is not { } w) return false;
        if (w.InputDim != vocab || w.OutputDim != hiddenSize)
            throw new InvalidOperationException($"LoRA adapter '{lora.Source.Name}' embed_tokens factors {w.InputDim}x{w.OutputDim} do not match the embedding table {vocab}x{hiddenSize}.");
        int rows = tokenIds.Length;
        if (rows == 0) return false;
        if (!DeltaActive(lora, LoraAdapter.EmbedTokensSite))
        {
            // scale 0 with a DoRA magnitude: peft still rescales by g = m / ||W0|| (no delta term)
            ApplyG(cmdBuf, lora, LoraAdapter.EmbedTokensSite, hidden, rows, hiddenSize);
            AppliedEmbedding++;
            return true;
        }
        EnsureGather();
        long tokBytes = (long)rows * sizeof(int);
        if (_tokens is null || _tokensBytes < tokBytes)
        {
            _tokens?.Dispose();
            _tokens = _device.Allocate(Math.Max(tokBytes, 256));
            _tokensBytes = Math.Max(tokBytes, 256);
            _seen = default;
        }
        if (Mutant == ModelSiteLoraMutant.EmbeddingTokenPlusOne)
        {
            var shifted = new int[rows];
            for (int i = 0; i < rows; i++) shifted[i] = (tokenIds[i] + 1) % vocab;
            _device.Upload(MemoryMarshal.AsBytes(shifted.AsSpan()), _tokens);
        }
        else _device.Upload(MemoryMarshal.AsBytes(tokenIds), _tokens);
        var tmp = _tmp;
        if (tmp is null || tmp.Size < (long)rows * w.Rank * sizeof(float))
            throw new InvalidOperationException("The model-site LoRA scratch was not prepared (VulkanModelSiteLora.Prepare) for this many rows.");
        NoteBindings(lora, hidden.Handle, 0, 0, _tokens.Handle);

        KernelSupport.ComputeTransferFullBarrier(cmdBuf);   // the base gather (a copy or a compute dispatch) wrote the residual rows this delta accumulates onto
        Span<nint> bufs = stackalloc nint[3] { _tokens.Handle, w.B.Handle, tmp.Handle };
        Span<uint> pc = stackalloc uint[4];
        for (int rep = Mutant == ModelSiteLoraMutant.EmbeddingDoubled ? 2 : 1; rep > 0; rep--)
        {
            nint set = _gatherCache!.GetOrCreate(bufs);
            VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _gatherPipeline!.Pipeline);
            VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _gatherPipeline.Layout, 0, 1, set, 0, 0);
            uint strideVocab = Mutant == ModelSiteLoraMutant.EmbeddingWrongStride ? (uint)w.Rank : (uint)vocab;
            pc[0] = strideVocab; pc[1] = (uint)w.Rank; pc[2] = (uint)rows; pc[3] = lora.Format == VulkanLoraAdapter.FactorFormat.F32 ? 2u : (uint)lora.Format;
            fixed (uint* p = pc)
                VulkanApi.vkCmdPushConstants(cmdBuf, _gatherPipeline.Layout, VkShaderStageFlags.Compute, 0, 4 * sizeof(uint), (nint)p);
            VulkanApi.vkCmdDispatch(cmdBuf, (uint)(((long)rows * w.Rank + 63) / 64), 1, 1);
            if (_device.ActiveHazards is null) KernelSupport.ComputeToComputeBarrier(cmdBuf);
            Kernel(lora.Format).RecordStageA(cmdBuf, tmp, w.A, hidden, rows, hiddenSize, w.Rank);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        ApplyG(cmdBuf, lora, LoraAdapter.EmbedTokensSite, hidden, rows, hiddenSize);   // DoRA: g (.) (W[t] + s dW[t]) BEFORE the host's embedding scale
        AppliedEmbedding++;
        return true;
    }

    /// <summary>
    /// Records <c>y += A (B x)</c> for the LM-head site on <paramref name="rows"/> final-normed F32 rows <paramref name="x"/> into the F32 logits <paramref name="y"/> (<c>[rows, vocab]</c>), right after the
    /// base head matmul and before any soft-cap / divisor. Returns false (records nothing) when the adapter has no active head site.
    /// </summary>
    public bool ApplyHead(nint cmdBuf, VulkanLoraAdapter lora, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, int hiddenSize, int vocab)
    {
        if (Mutant == ModelSiteLoraMutant.DropHead) return false;
        if (ActiveHead(lora) is not { } w) return false;
        if (w.InputDim != hiddenSize || w.OutputDim != vocab)
            throw new InvalidOperationException($"LoRA adapter '{lora.Source.Name}' lm_head factors {w.InputDim}x{w.OutputDim} do not match the head {hiddenSize}x{vocab}.");
        if (!DeltaActive(lora, LoraAdapter.LmHeadSite))
        {
            ApplyG(cmdBuf, lora, LoraAdapter.LmHeadSite, y, rows, vocab);   // scale 0 + DoRA: logits = g (.) (W h), no delta term
            AppliedHead++;
            return true;
        }
        var tmp = _tmp;
        if (tmp is null || tmp.Size < (long)rows * w.Rank * sizeof(float))
            throw new InvalidOperationException("The model-site LoRA scratch was not prepared (VulkanModelSiteLora.Prepare) for this many rows.");
        NoteBindings(lora, 0, x.Handle, y.Handle, 0);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);   // the base head wrote y; the normed rows x are final
        for (int rep = Mutant == ModelSiteLoraMutant.HeadDoubled ? 2 : 1; rep > 0; rep--)
        {
            Kernel(lora.Format).Record(cmdBuf, x, w.B, w.A, y, tmp, seqLen: rows, inputDim: hiddenSize, outputDim: vocab, rank: w.Rank);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        ApplyG(cmdBuf, lora, LoraAdapter.LmHeadSite, y, rows, vocab);   // DoRA: g (.) (W h + s A B h), on the raw logits before any soft-cap
        AppliedHead++;
        return true;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var k in _kernels.Values) k.Dispose();
        _kernels.Clear();
        if (_gatherPool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _gatherPool, 0);
        _gatherPipeline?.Dispose();
        _gatherModule?.Dispose();
        _tmp?.Dispose();
        _tokens?.Dispose();
        foreach (var e in _g.Values) e.G.Dispose();
        _g.Clear();
        if (_scalePoolEmb != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _scalePoolEmb, 0);
        if (_scalePoolHead != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _scalePoolHead, 0);
        _scalePipeline?.Dispose();
        _scaleModule?.Dispose();
    }
}
