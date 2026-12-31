using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.KvCache.Codecs;
using DotLLM.Models.Architectures;

namespace DotLLM.Server;

/// <summary>
/// The one place <c>serve</c>, <c>run</c>, <c>chat</c> and <c>bench</c> turn a TurboQuant KV request into a cache (#1892): parse the flags
/// per side, prepare the host, ask <see cref="TurboQuantKvSupport"/> whether it really runs, and build the in-place cache of the
/// backend. Four commands calling one helper is how they stay identical on CPU, CUDA and Vulkan; nothing here falls back to another cache.
/// </summary>
public static class TurboQuantKv
{
    private static long s_inPlaceCaches, s_scratchCaches;
    private static readonly AsyncLocal<Action<IKvCache>?> s_observer = new();

    /// <summary>
    /// Test hook, scoped to the calling async context: receives every cache the factories of <see cref="CreateFactory"/> build there (so a
    /// test can assert the type and bytes of what ITS command built, which the process-wide counters cannot show under parallel tests).
    /// </summary>
    internal static Action<IKvCache>? Observer { get => s_observer.Value; set => s_observer.Value = value; }

    private static T Built<T>(T cache) where T : IKvCache
    {
        s_observer.Value?.Invoke(cache);
        return cache;
    }

    /// <summary>In-place TurboQuant caches the factories of <see cref="CreateFactory"/> have built since process start (diagnostic / test: proves a command built the in-place cache).</summary>
    public static long InPlaceCachesBuilt => Interlocked.Read(ref s_inPlaceCaches);

    /// <summary>Dequant-scratch TurboQuant caches (the CPU <c>tq*q</c> path) built since process start (diagnostic / test).</summary>
    public static long ScratchCachesBuilt => Interlocked.Read(ref s_scratchCaches);

    /// <summary>
    /// Parses the raw K and V flags (and <c>--cache-window</c>) into one <see cref="KvCacheConfig"/>, K and V independently (#1888): a TurboQuant
    /// side carries its own bit width and QJL flag, and <paramref name="formatMismatch"/> reports two TurboQuant sides that disagree.
    /// </summary>
    /// <param name="keyText">The K flag as given (null = f32).</param>
    /// <param name="valueText">The V flag as given (null = f32).</param>
    /// <param name="cacheWindow">The <c>--cache-window</c> value.</param>
    /// <param name="formatMismatch">The mixed-format refusal, or null.</param>
    /// <returns>The KV configuration.</returns>
    public static KvCacheConfig Parse(string? keyText, string? valueText, int cacheWindow, out string? formatMismatch)
    {
        var keyDType = KvCacheConfig.ParseDType(keyText ?? "f32", out int kBits, out bool kQjl);
        var valueDType = KvCacheConfig.ParseDType(valueText ?? "f32", out int vBits, out bool vQjl);
        bool kTq = keyDType == KvCacheDType.TurboQuant, vTq = valueDType == KvCacheDType.TurboQuant;
        int bits = kTq ? kBits : vTq ? vBits : 0;
        bool qjl = kTq ? kQjl : vTq && vQjl;
        formatMismatch = kTq && vTq && TurboQuantKvSupport.FormatsDiffer(kBits, kQjl, vBits, vQjl)
            ? TurboQuantKvSupport.MixedFormatRefusal(keyText!, valueText!)
            : null;
        return new KvCacheConfig(keyDType, valueDType, Math.Max(0, cacheWindow), TurboQuantBits: bits > 0 ? bits : TurboQuantKvSupport.DefaultBits, TurboQuantUseQjl: qjl);
    }

    /// <summary>
    /// The loud, neutral warning an accepted TurboQuant request on Qwen4-35B-A3B (<c>qwen4exp</c>) prints at startup (#2299, decision D7): TurboQuant KV below 8 bits is
    /// opt-in there (tq8 is the Vulkan default, F16 elsewhere) and its quality is gated but visibly above F16. Null for any other host or for 8 bits.
    /// </summary>
    /// <param name="kv">The accepted request.</param>
    /// <param name="config">The model configuration.</param>
    /// <param name="isEdge0">Whether the checkpoint is an Edge0 skeleton (refused earlier; never warned about).</param>
    /// <returns>The warning text, or null.</returns>
    public static string? QualityWarning(KvCacheConfig kv, ModelConfig config, bool isEdge0 = false)
    {
        ArgumentNullException.ThrowIfNull(config);
        if (!kv.IsTurboQuantAny || config.Architecture != Architecture.Qwen4Exp || isEdge0 || kv.TurboQuantBits >= 8) return null;
        return $"WARNING: TurboQuant KV at {kv.TurboQuantBits} bits per coordinate is a lower-precision KV format for {config.Architecture} (Qwen4-35B-A3B); " +
               "it passes the KL gate (0.0287 / 0.0270 at c256 / 8K against 0.0389) but sits visibly above F16 (+0.006 / +0.008 mean KL, top-1 -0.7 / -1.3 points); it is opt-in (tq8 is the Vulkan default, F16 elsewhere). Compare against F16 before relying on it; tq8 is the higher-precision choice. Tracked in #2299.";
    }

    /// <summary>
    /// The refusal decidable before the model loads: mixed formats, QJL on an explicit GPU, the cache window, the paged cache, the
    /// geometry, a draft model. Null when nothing is wrong yet; <see cref="PostLoadRefusal"/> then decides the rest.
    /// </summary>
    /// <param name="kv">The parsed request.</param>
    /// <param name="formatMismatch">The mismatch message from <see cref="Parse"/>.</param>
    /// <param name="command">The command.</param>
    /// <param name="backend">The backend, <see cref="KvBackendKind.Unknown"/> for an <c>auto</c> device.</param>
    /// <param name="paged">Whether the paged cache is selected.</param>
    /// <param name="config">The model configuration, or null when not known.</param>
    /// <param name="hasDraftModel">Whether a speculative draft model is configured.</param>
    /// <param name="isEdge0">Whether the checkpoint is an Edge0 skeleton (refused: TurboQuant KV is not validated for it).</param>
    /// <returns>The refusal, or null.</returns>
    public static string? PreLoadRefusal(KvCacheConfig kv, string? formatMismatch, KvCommand command, KvBackendKind backend, bool paged,
        ModelConfig? config, bool hasDraftModel, bool isEdge0 = false)
    {
        if (formatMismatch is not null) return formatMismatch;
        return TurboQuantKvSupport.RefusalReason(kv, new TurboQuantContext(
            command, backend, paged, config,
            // A never-paged architecture skips the paged rule only once its host runs the request in place (#2299); the load is not needed to know.
            HostSupportsInPlace: config is not null && TurboQuantKvSupport.ArchitectureRunsInPlace(config, isEdge0) ? true : null,
            hasDraftModel, MtpWillAttach: false, CacheWindow: kv.MixedPrecisionWindowSize,
            HostNeverPaged: config is not null ? TurboQuantKvSupport.NeverPagedArchitecture(config) : null,
            HostIsEdge0: isEdge0 ? true : null));
    }

    /// <summary>
    /// The authoritative refusal once <paramref name="model"/> has loaded. For a Vulkan host it first builds the in-place twin set (the
    /// codec constants are the Engine's, which the Vulkan project cannot see), then asks the host's own
    /// <see cref="IModel.SupportsInPlaceTurboQuant"/> and runs every rule of <see cref="TurboQuantKvSupport.RefusalReason"/>.
    /// Null means <see cref="CreateFactory"/> builds a cache that really runs TurboQuant.
    /// </summary>
    /// <param name="kv">The parsed request.</param>
    /// <param name="formatMismatch">The mismatch message from <see cref="Parse"/>.</param>
    /// <param name="command">The command.</param>
    /// <param name="paged">Whether the paged cache is selected.</param>
    /// <param name="config">The model configuration.</param>
    /// <param name="model">The loaded model.</param>
    /// <param name="hasDraftModel">Whether a speculative draft model is configured.</param>
    /// <param name="mtpWillAttach">Whether an MTP head will attach.</param>
    /// <returns>The refusal, or null.</returns>
    public static string? PostLoadRefusal(KvCacheConfig kv, string? formatMismatch, KvCommand command, bool paged, ModelConfig config,
        IModel model, bool hasDraftModel, bool mtpWillAttach)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (formatMismatch is not null) return formatMismatch;
        if (!kv.IsTurboQuantAny) return null;
        if (PrepareHost(model, kv, config) is { } prepareRefusal) return prepareRefusal;
        return TurboQuantKvSupport.RefusalReason(kv, new TurboQuantContext(
            command, TurboQuantKvSupport.BackendOf(model), paged, config, model.SupportsInPlaceTurboQuant(kv), hasDraftModel, mtpWillAttach,
            CacheWindow: kv.MixedPrecisionWindowSize, HostIsPlainCpuTransformer: model.GetType() == typeof(TransformerModel),
            HostNeverPaged: model.NeverUsesPagedKv,
            HostMtpSupportsInPlace: mtpWillAttach ? model.SupportsInPlaceTurboQuantMtp(kv) : null,
            HostIsEdge0: (model as IInPlaceTurboQuantPreparable)?.IsEdge0Host == true ? true : null));
    }

    /// <summary>
    /// Builds a Vulkan host's in-place twin set for the request when the geometry qualifies, so its capability can answer. A refused or
    /// impossible build changes nothing (the capability then says no and the request is refused).
    /// </summary>
    private static string? PrepareHost(IModel model, KvCacheConfig kv, ModelConfig config)
    {
        // The Qwen4Exp hosts (CPU, Vulkan, CUDA) prepare themselves per instance from the request (#2299): no static, no environment variable.
        if (model is IInPlaceTurboQuantPreparable preparable)
        {
            if (kv.IsTurboQuantAny && !preparable.IsEdge0Host && TurboQuantInPlaceSupport.Eligible(kv, config))
            {
                try
                {
                    // The Vulkan project cannot see the Engine codec: hand it the constants (idempotent for the same codec; throws once a different format is live).
                    if (model is DotLLM.Vulkan.VulkanQwen4ExpTransformerModel vq4e)
                    {
                        var qk = new TurboQuantCodec(config.HeadDim, kv.TurboQuantBits, kv.TurboQuantSeed);
                        var qv = new TurboQuantCodec(config.HeadDim, kv.TurboQuantBits, kv.TurboQuantSeed ^ TurboQuantCodec.VSeedMask);
                        vq4e.TryUseInPlaceTurboQuantKv(qk.MseBits, qk.Centroids, qk.RotationSigns, qv.RotationSigns, qk.InvSqrtD, seed: kv.TurboQuantSeed);
                    }
                    preparable.TryPrepareInPlaceTurboQuantKv(kv);
                }
                catch (InvalidOperationException e)
                {
                    // A second, different request on an instance whose KV already exists (or whose load plan was sized for other bits): a refusal the caller reports, never a crash.
                    return $"TurboQuant KV request (tq{kv.TurboQuantBits}, seed {kv.TurboQuantSeed}) conflicts with the format this model instance already runs or was planned for: {e.Message} " +
                           $"Start a new instance (restart the server or reload the model) to change the KV format. TurboQuant on every backend is tracked in #{TurboQuantKvSupport.EpicIssue}.";
                }
            }
            return null;
        }
        if (model is not DotLLM.Vulkan.VulkanTransformerModel vk || !TurboQuantInPlaceSupport.Eligible(kv, config)) return null;
        var codecK = new TurboQuantCodec(config.HeadDim, kv.TurboQuantBits, kv.TurboQuantSeed);
        var codecV = new TurboQuantCodec(config.HeadDim, kv.TurboQuantBits, kv.TurboQuantSeed ^ TurboQuantCodec.VSeedMask);
        vk.TryUseInPlaceTurboQuantKv(DotLLM.Vulkan.VulkanModelLoader.ResolveSpvDir(), codecK.MseBits,
            codecK.Centroids, codecK.RotationSigns, codecV.RotationSigns, codecK.InvSqrtD);
        return null;
    }

    /// <summary>
    /// The per-request KV factory for a TurboQuant request that <see cref="PostLoadRefusal"/> accepted: the CPU
    /// <see cref="TurboQuantInPlaceKvCache"/> (MSE; <c>tq*q</c> keeps the scratch <see cref="TurboQuantKvCache"/> until step 5), the CUDA
    /// host's <c>CreateKvCache</c>, or the Vulkan host's in-place cache. A host that cannot throws: there is no other cache to build.
    /// </summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="kv">The accepted request.</param>
    /// <returns>The factory.</returns>
    /// <exception cref="NotSupportedException">The host does not run this request in place and it is not the CPU QJL path.</exception>
    public static Func<ModelConfig, int, IKvCache> CreateFactory(IModel model, KvCacheConfig kv)
    {
        ArgumentNullException.ThrowIfNull(model);
        // A Vulkan host's capability is only meaningful once its twin set is built for this request: build it here, so the factory never
        // depends on a caller having run PostLoadRefusal first.
        string? prepareRefusal = null;
        if (model is DotLLM.Vulkan.VulkanTransformerModel vkHost)
            prepareRefusal = PrepareHost(vkHost, kv, vkHost.Config);
        else if (model is IInPlaceTurboQuantPreparable)
            prepareRefusal = PrepareHost(model, kv, model.Config);
        if (prepareRefusal is not null) throw new NotSupportedException(prepareRefusal);
        switch (model)
        {
            case DotLLM.Cuda.CudaTransformerModel cuda when cuda.SupportsInPlaceTurboQuant(kv):
                return (_, size) => { Interlocked.Increment(ref s_inPlaceCaches); return Built(cuda.CreateKvCache(size, kv)); };
            case DotLLM.Vulkan.VulkanTransformerModel vk when vk.SupportsInPlaceTurboQuant(kv):
                return (_, size) => { Interlocked.Increment(ref s_inPlaceCaches); return Built(vk.CreateKvCache(size)); };
            case DotLLM.Vulkan.VulkanTransformerModel:
                throw new NotSupportedException(
                    "TurboQuant KV does not run in place on this Vulkan host for this request: its twin set could not be built complete " +
                    "(a missing _kvtq shader or an unsupported geometry, head dim or format), so no cache is built. See #1892; hybrid hosts: #1900.");
            case TransformerModel when kv.TurboQuantUseQjl:
                return (cfg, size) =>
                {
                    Interlocked.Increment(ref s_scratchCaches);
                    return Built(new TurboQuantKvCache(KvGeometry.SlotCount(cfg), cfg.NumKvHeads, cfg.HeadDim, size,
                        kv.TurboQuantBits, kv.TurboQuantSeed, useQjl: true));
                };
            case TransformerModel tm when tm.SupportsInPlaceTurboQuant(kv):
                return (cfg, size) =>
                {
                    Interlocked.Increment(ref s_inPlaceCaches);
                    return Built(new TurboQuantInPlaceKvCache(KvGeometry.SlotCount(cfg), cfg.NumKvHeads, cfg.HeadDim, size,
                        kv.TurboQuantBits, kv.TurboQuantSeed));
                };
            // The Qwen4Exp hosts (#2299). Their capability is false until their backend step lands, so these arms are not reachable yet; they exist so the
            // step that flips a capability changes the host, not this switch. Each builds the host's own in-place cache: nothing falls through to the F16 cache.
            case DotLLM.Models.Architectures.Qwen4ExpTransformerModel when model.SupportsInPlaceTurboQuant(kv):
                return (cfg, size) =>
                {
                    Interlocked.Increment(ref s_inPlaceCaches);
                    return Built(new TurboQuantInPlaceKvCache(KvGeometry.SlotCount(cfg), cfg.NumKvHeads, cfg.HeadDim, size,
                        kv.TurboQuantBits, kv.TurboQuantSeed));
                };
            case DotLLM.Vulkan.VulkanQwen4ExpTransformerModel vq4e when model.SupportsInPlaceTurboQuant(kv):
                return (_, size) => { Interlocked.Increment(ref s_inPlaceCaches); return Built(vq4e.CreateKvCache(size)); };
            case DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel cq4e when model.SupportsInPlaceTurboQuant(kv):
                return (_, size) => { Interlocked.Increment(ref s_inPlaceCaches); return Built(cq4e.CreateKvCache(size)); };
            default:
                throw new NotSupportedException(
                    $"TurboQuant KV does not run in place on {model.GetType().Name} (#1900); there is no other TurboQuant cache to build.");
        }
    }
}
