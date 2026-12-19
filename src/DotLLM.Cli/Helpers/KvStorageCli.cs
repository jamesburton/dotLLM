using System.ComponentModel;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cuda.Architectures;
using Spectre.Console.Cli;

namespace DotLLM.Cli.Helpers;

/// <summary>
/// Shared <c>--kv-quant-k</c> / <c>--kv-quant-v</c> options (issue #967) for <c>run</c>, <c>bench</c>
/// and <c>serve</c>. Same value grammar as <c>--cache-type-k/-v</c> (<c>f16</c>, <c>q8_0</c>, <c>q4_0</c>);
/// where a command also has <c>--cache-type-*</c> the two are synonyms and must not conflict.
/// </summary>
public abstract class KvQuantSettings : CommandSettings
{
    /// <summary>KV key storage format.</summary>
    [CommandOption("--kv-quant-k")]
    [Description("KV-cache key storage: f16, q8_0, q4_0, or TurboQuant tq1..tq8 (both sides the same tq format). Synonym of --cache-type-k. For the CUDA hybrid-dense " +
                 "model (Bonsai-2 / qwen35) overrides DOTLLM_HYBRID_KV; quantized KV needs numKvHeads*headDim % 32 == 0. The CPU q8_0/q4_0 cache (run, chat, serve, bench, perplexity) also needs head_dim % 32 == 0 and refuses at startup otherwise.")]
    public string? KvQuantK { get; set; }

    /// <summary>KV value storage format.</summary>
    [CommandOption("--kv-quant-v")]
    [Description("KV-cache value storage: f16, q8_0, q4_0, or TurboQuant tq1..tq8 (both sides the same tq format). Synonym of --cache-type-v. See --kv-quant-k.")]
    public string? KvQuantV { get; set; }
}

/// <summary>Where a model's KV cache lives, as far as honouring KV-storage flags is concerned.</summary>
public enum KvFlagTarget
{
    /// <summary>CUDA Qwen3HybridDense: owns its KV and honours the flags (this issue).</summary>
    CudaHybridDense,
    /// <summary>CUDA plain transformer: honours quantized KV via the engine cache (run/serve only).</summary>
    CudaPlain,
    /// <summary>CPU backends: honour via the engine's QuantizedKvCache (run/serve only).</summary>
    Cpu,
    /// <summary>Vulkan VulkanTransformerModel: device-resident KV, quantized storage supported.</summary>
    VulkanQuantSupported,
    /// <summary>Vulkan: device-resident KV, no quantized storage.</summary>
    Vulkan,
    /// <summary>Vulkan Qwen3HybridDense (Bonsai 2): owns its KV and honours f32 / f16 (issue #1102).</summary>
    VulkanHybridDense,
    /// <summary>A model that owns its KV (split GPU/CPU, MoE-hybrid, Nemotron-H) and has no quantized storage.</summary>
    OwnCacheUnsupported,
    /// <summary>
    /// Qwen4-35B-A3B (<c>qwen4exp</c>) on CUDA or Vulkan, not Edge0 (#2309): owns its K/V and stores F16 or Q8_0 per instance (<c>ConfigureKvStorage</c>); <c>Apply</c>
    /// refuses what it cannot store (q4_0, a K/V pair that differs, a window).
    /// </summary>
    Qwen4Exp,
    /// <summary>Unknown model type: handled by the generic engine cache path.</summary>
    Other,
}

/// <summary>A parsed KV storage request: which flags were given and what they resolved to.</summary>
internal sealed record KvStorageRequest(
    KvCacheDType? Key, KvCacheDType? Value, string? KeyFlag, string? ValueFlag, int CacheWindow = 0,
    string? KeyText = null, string? ValueText = null)
{
    /// <summary>True when any key/value flag (or a non-zero window) was supplied.</summary>
    public bool IsSpecified => Key is not null || Value is not null || CacheWindow > 0;

    /// <summary>No flags given.</summary>
    public static KvStorageRequest None { get; } = new(null, null, null, null);
}

/// <summary>Flag parsing, the warn/reject matrix and apply/summary glue shared by run, bench and serve.</summary>
internal static class KvStorageCli
{
    /// <summary>Help for <c>--cache-type-k</c> on run/chat/serve.</summary>
    public const string CacheTypeKHelp =
        "KV-cache KEY storage: f32, f16, q8_0 or q4_0 (bytes/element 4, 2, 1.0625, 0.5625). Synonym of --kv-quant-k where that exists " +
        "(give only one; conflicting values are an error). Unset: the backend default - F32 in the contiguous CPU cache (run/chat), F16 in GPU caches, " +
        "Q8_0 blocks in the paged CPU cache (pass f16 for BOTH K and V to keep F16 there). On the CUDA hybrid-dense model (Bonsai-2, Qwen3.5/3.6) " +
        "f32 means 'not given' (DOTLLM_HYBRID_KV applies) and quantized KV needs numKvHeads*headDim % 32 == 0. The CPU q8_0/q4_0 cache also needs head_dim % 32 == 0 (one head is read at a time; refused at startup otherwise). 'run' and 'bench' warn when the " +
        "model/backend cannot honour a format. TurboQuant (tq, tq1..tq8; pass the same value for -k and -v) is read in place, as codes plus " +
        "norms with no decoded history, on the CPU, dense CUDA and Vulkan hosts for serve (--no-paged), run, chat and bench, and on Qwen4-35B-A3B (qwen4exp) on CPU, CUDA and Vulkan (opt-in on CPU and CUDA, where F16 stays the default; on an explicit Vulkan device with no flag and no DOTLLM_VK_QWEN4EXP_KV the default is tq8, pass f16 for BOTH K and V for F16; serve needs no --no-paged there); other hybrid, recurrent, MLA and pipeline hosts " +
        "refuse it (#1887). The QJL form (trailing q) runs on the CPU only (#1894). Sizing: docs/CLI.md#kv-cache-sizing.";

    /// <summary>Help for <c>--cache-type-v</c> on run/chat/serve.</summary>
    public const string CacheTypeVHelp =
        "KV-cache VALUE storage: f32, f16, q8_0 or q4_0 (bytes/element 4, 2, 1.0625, 0.5625). Synonym of --kv-quant-v where that exists. " +
        "K and V may differ (e.g. -k q8_0 -v q4_0), except TurboQuant, which must match on both sides. See --cache-type-k.";

    /// <summary>Help for <c>--cache-window</c>.</summary>
    public const string CacheWindowHelp =
        "Mixed-precision window: the most recent N tokens stay in full precision, older tokens are quantized on eviction (0 = quantize everything). " +
        "Only used when --cache-type-k/-v is q8_0 or q4_0; ignored by the hybrid-dense models, which store the whole KV in one format. " +
        "Refused with TurboQuant, whose cache holds codes only.";

    /// <summary>Help for <c>--paged</c> on run/chat.</summary>
    public const string PagedHelp =
        "Use the paged KV cache (fixed-size blocks allocated on demand, ref-counted for prefix sharing) instead of the contiguous cache " +
        "sized up-front to prompt + --max-tokens. Opt-in here; 'serve' is paged by default (--no-paged to turn off). Needs a uniform per-layer KV width " +
        "(Gemma-4 / MiMo-V2 use the contiguous cache).";
    /// <summary>
    /// The TurboQuant refusal decidable before the model loads (#1888, #1892), from the raw K / V flag text: mixed formats, QJL on a named
    /// GPU, <c>--cache-window</c>, the paged cache. The host-dependent rules run after the load (<see cref="DotLLM.Server.TurboQuantKv.PostLoadRefusal"/>).
    /// Null when neither side asks for TurboQuant, or a value does not parse (the flag parser reports that).
    /// </summary>
    /// <param name="command">The command.</param>
    /// <param name="keyText">The K flag as given, or null.</param>
    /// <param name="valueText">The V flag as given, or null.</param>
    /// <param name="cacheWindow">The <c>--cache-window</c> value.</param>
    /// <param name="paged">Whether the paged cache was asked for.</param>
    /// <param name="device">The <c>--device</c> value; null or <c>auto</c> leaves the backend to the post-load pass.</param>
    /// <param name="hasDraftModel">Whether <c>--speculative-model</c> was given (its KV would not be TurboQuant).</param>
    /// <returns>The refusal reason, or null.</returns>
    internal static string? TurboQuantRefusal(DotLLM.Server.KvCommand command, string? keyText, string? valueText,
        int cacheWindow = 0, bool paged = false, string? device = null, bool hasDraftModel = false)
    {
        KvCacheConfig kv;
        string? mismatch;
        try
        {
            kv = DotLLM.Server.TurboQuantKv.Parse(string.IsNullOrWhiteSpace(keyText) ? null : keyText.Trim(),
                string.IsNullOrWhiteSpace(valueText) ? null : valueText.Trim(), cacheWindow, out mismatch);
        }
        catch (ArgumentException)
        {
            return null;
        }
        var backend = DotLLM.Server.KvBackendKind.Unknown;
        if (!string.IsNullOrWhiteSpace(device) && DotLLM.Server.DeviceSpec.TryParse(device, out var spec, out _))
            backend = spec.Kind switch
            {
                DotLLM.Server.DeviceKind.Cpu => DotLLM.Server.KvBackendKind.Cpu,
                DotLLM.Server.DeviceKind.Cuda => DotLLM.Server.KvBackendKind.Cuda,
                DotLLM.Server.DeviceKind.Vulkan => DotLLM.Server.KvBackendKind.Vulkan,
                _ => DotLLM.Server.KvBackendKind.Unknown,
            };
        return DotLLM.Server.TurboQuantKv.PreLoadRefusal(kv, mismatch, command, backend, paged, config: null, hasDraftModel: hasDraftModel);
    }

    /// <summary>
    /// The Qwen4-35B-A3B (<c>qwen4exp</c>) K/V refusal decidable before the weights load (#2309): a quantized side next to an unquantized one, and (for an explicit GPU
    /// device) q4_0, a K/V pair that differs and <c>--cache-window</c>. Null for any other architecture, TurboQuant (its own refusal) and an <c>auto</c> device, whose
    /// backend-specific rules the post-load <see cref="Apply(IModel, KvStorageRequest)"/> repeats.
    /// </summary>
    /// <param name="config">The model configuration.</param>
    /// <param name="keyText">The K flag as given, or null.</param>
    /// <param name="valueText">The V flag as given, or null.</param>
    /// <param name="cacheWindow">The <c>--cache-window</c> value.</param>
    /// <param name="device">The <c>--device</c> value.</param>
    /// <param name="isEdge0">Whether the checkpoint is an Edge0 skeleton.</param>
    /// <returns>The refusal reason, or null.</returns>
    internal static string? Qwen4ExpRefusal(DotLLM.Core.Models.ModelConfig config, string? keyText, string? valueText, int cacheWindow, string? device, bool isEdge0 = false)
    {
        if (config.Architecture != DotLLM.Core.Configuration.Architecture.Qwen4Exp) return null;
        var backend = DotLLM.Server.KvBackendKind.Unknown;
        if (!string.IsNullOrWhiteSpace(device) && DotLLM.Server.DeviceSpec.TryParse(device, out var spec, out _))
            backend = spec.Kind switch
            {
                DotLLM.Server.DeviceKind.Cpu => DotLLM.Server.KvBackendKind.Cpu,
                DotLLM.Server.DeviceKind.Cuda => DotLLM.Server.KvBackendKind.Cuda,
                DotLLM.Server.DeviceKind.Vulkan => DotLLM.Server.KvBackendKind.Vulkan,
                _ => DotLLM.Server.KvBackendKind.Unknown,
            };
        return DotLLM.Server.Qwen4ExpKv.Refusal(keyText, valueText, cacheWindow, backend, isEdge0, out _);
    }

    /// <summary>
    /// Whether <c>bench</c> builds the engine's CPU <see cref="DotLLM.Engine.KvCache.QuantizedKvCache"/> itself (#2309): only Qwen4-35B-A3B on the CPU, and only for
    /// a q8_0 / q4_0 request. Every other model and backend owns its cache (or ignores the flag with a warning).
    /// </summary>
    internal static bool UsesEngineQuantizedCache(DotLLM.Core.Configuration.Architecture architecture, string backend, KvCacheConfig kv)
        => architecture == DotLLM.Core.Configuration.Architecture.Qwen4Exp && backend == "cpu" && kv.IsQuantized;

    /// <summary>
    /// The KV configuration of a parsed request, with a TurboQuant side's bit width and QJL flag (#1892): run, chat and bench used to drop
    /// both at parse time and build the default cache.
    /// </summary>
    /// <param name="request">The parsed flags.</param>
    /// <param name="cacheWindow">The <c>--cache-window</c> value.</param>
    /// <param name="formatMismatch">The mixed-format refusal, or null.</param>
    /// <returns>The configuration.</returns>
    internal static KvCacheConfig BuildKvConfig(KvStorageRequest request, int cacheWindow, out string? formatMismatch)
        => DotLLM.Server.TurboQuantKv.Parse(request.KeyText, request.ValueText, cacheWindow, out formatMismatch);

    /// <summary>
    /// Builds a request from the raw option strings. <c>--kv-quant-*</c> and <c>--cache-type-*</c> are
    /// synonyms; giving both with different values is an error.
    /// </summary>
    public static bool TryBuild(
        string? cacheTypeK, string? cacheTypeV, string? kvQuantK, string? kvQuantV, int cacheWindow,
        out KvStorageRequest request, out string? error)
    {
        request = KvStorageRequest.None;
        error = null;
        try
        {
            if (!TrySide("key", "--cache-type-k", cacheTypeK, "--kv-quant-k", kvQuantK,
                    out var key, out var keyFlag, out error)) return false;
            if (!TrySide("value", "--cache-type-v", cacheTypeV, "--kv-quant-v", kvQuantV,
                    out var value, out var valueFlag, out error)) return false;
            // The raw text keeps f16 apart from f32, which KvCacheDType folds together (the Vulkan host stores either, #1102).
            request = new KvStorageRequest(key, value, keyFlag, valueFlag, Math.Max(0, cacheWindow),
                KeyText: kvQuantK ?? cacheTypeK, ValueText: kvQuantV ?? cacheTypeV);
            return true;
        }
        catch (ArgumentException ex)
        {
            error = ex.Message;
            return false;
        }
    }

    private static bool TrySide(
        string side, string nameA, string? rawA, string nameB, string? rawB,
        out KvCacheDType? dtype, out string? flag, out string? error)
    {
        dtype = null; flag = null; error = null;
        var a = HybridKvStorage.ParseFlag(rawA);
        var b = HybridKvStorage.ParseFlag(rawB);
        if (a is not null && b is not null && a != b)
        {
            error = $"{nameA} ({rawA}) and {nameB} ({rawB}) are synonyms for the KV {side} format but disagree; pass only one.";
            return false;
        }
        dtype = b ?? a;
        flag = b is not null ? nameB : a is not null ? nameA : null;
        return true;
    }

    /// <summary>
    /// The warning matrix: one message per flag that the selected model/backend cannot honour (never silent).
    /// </summary>
    /// <param name="request">Parsed flags.</param>
    /// <param name="target">Model/backend classification.</param>
    /// <param name="modelName">Architecture / model label for the message.</param>
    /// <param name="backend">Backend label (cpu, cuda, vulkan).</param>
    /// <param name="engineCacheHonoured">True for run/serve, whose engine cache implements quantized KV for plain and CPU models; false for bench (SimpleKvCache).</param>
    public static IReadOnlyList<string> Warnings(
        KvStorageRequest request, KvFlagTarget target, string modelName, string backend, bool engineCacheHonoured)
    {
        var list = new List<string>();
        if (!request.IsSpecified) return list;

        bool honoured = target switch
        {
            KvFlagTarget.CudaHybridDense => true,
            KvFlagTarget.VulkanHybridDense => true,   // Apply rejects what it cannot store (q8_0, q4_0, mixed K/V)
            KvFlagTarget.VulkanQuantSupported => true,
            KvFlagTarget.Qwen4Exp => true,            // Apply stores f16 / q8_0 and rejects the rest (#2309)
            KvFlagTarget.CudaPlain or KvFlagTarget.Cpu or KvFlagTarget.Other => engineCacheHonoured,
            _ => false,
        };

        string Why() => target switch
        {
            KvFlagTarget.Vulkan => "the Vulkan backend has no quantized KV storage",
            KvFlagTarget.OwnCacheUnsupported => "this model owns its KV cache and has no quantized storage",
            KvFlagTarget.Cpu or KvFlagTarget.CudaPlain or KvFlagTarget.Other =>
                "this command uses a plain full-precision KV cache (quantized KV is honoured by 'run' and 'serve')",
            _ => "unsupported",
        };

        if (!honoured)
        {
            if (request.Key is not null)
                list.Add($"{request.KeyFlag} {HybridKvStorage.Label(request.Key.Value, request.Key.Value)} is ignored: {Why()} (model {modelName}, backend {backend}).");
            if (request.Value is not null)
                list.Add($"{request.ValueFlag} {HybridKvStorage.Label(request.Value.Value, request.Value.Value)} is ignored: {Why()} (model {modelName}, backend {backend}).");
        }

        if (request.CacheWindow > 0 && target is KvFlagTarget.CudaHybridDense or KvFlagTarget.VulkanHybridDense)
            list.Add($"--cache-window {request.CacheWindow} is ignored: the hybrid-dense model stores the whole KV in one format " +
                     $"(no mixed-precision window) (model {modelName}, backend {backend}).");
        return list;
    }

    /// <summary>Classifies a loaded model.</summary>
    public static KvFlagTarget Classify(IModel model, bool isVulkan)
    {
        if (isVulkan)
        {
            return model switch
            {
                DotLLM.Vulkan.VulkanTransformerModel => KvFlagTarget.VulkanQuantSupported,
                DotLLM.Vulkan.VulkanQwen3HybridDenseTransformerModel => KvFlagTarget.VulkanHybridDense,
                DotLLM.Vulkan.VulkanQwen4ExpTransformerModel q4e when !q4e.IsEdge0Host => KvFlagTarget.Qwen4Exp,   // #2309
                _ => KvFlagTarget.Vulkan,
            };
        }
        return model switch
        {
            CudaQwen3HybridDenseTransformerModel => KvFlagTarget.CudaHybridDense,
            // #2309: only the Qwen4Exp configuration of this class; the Qwen3.5-MoE hybrid it also serves keeps refusing, and Edge0 is unchanged.
            CudaQwen3MoeHybridTransformerModel { Config.Architecture: Architecture.Qwen4Exp, IsEdge0Host: false } => KvFlagTarget.Qwen4Exp,
            HybridQwen3HybridDenseTransformerModel or DotLLM.Cuda.HybridTransformerModel
                or CudaQwen3MoeHybridTransformerModel or CudaNemotronHTransformerModel or CudaLfm2MoeTransformerModel or CudaLfm3TransformerModel => KvFlagTarget.OwnCacheUnsupported,
            DotLLM.Cuda.CudaTransformerModel => KvFlagTarget.CudaPlain,
            _ when model.GetType().Namespace?.StartsWith("DotLLM.Vulkan", StringComparison.Ordinal) == true => KvFlagTarget.Vulkan,
            _ when model.GetType().Namespace?.StartsWith("DotLLM.Cuda", StringComparison.Ordinal) == true => KvFlagTarget.OwnCacheUnsupported,
            _ => KvFlagTarget.Cpu,
        };
    }

    /// <summary>
    /// Applies an explicit request to a CUDA hybrid-dense model (no-op for others). Throws
    /// <see cref="NotSupportedException"/> with a user-facing message for combinations that would be wrong.
    /// </summary>
    public static void Apply(IModel model, KvStorageRequest request) => Apply(model, request, null);

    /// <summary>
    /// <see cref="Apply(IModel, KvStorageRequest)"/> that also reports the one-line precedence notice (#2309) when a <c>--cache-type</c> flag overrides a set legacy
    /// <c>DOTLLM_*_QWEN4EXP_KV</c> variable.
    /// </summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="request">The parsed flags.</param>
    /// <param name="notice">Receives the notice, when there is one.</param>
    public static void Apply(IModel model, KvStorageRequest request, Action<string>? notice)
    {
        if (model is CudaLfm2MoeTransformerModel)
            CudaLfm2MoeTransformerModel.ValidateKvStorage(request.Key ?? KvCacheDType.F32, request.Value ?? KvCacheDType.F32, request.CacheWindow);
        if (model is CudaLfm3TransformerModel)
            CudaLfm3TransformerModel.ValidateKvStorage(request.Key ?? KvCacheDType.F32, request.Value ?? KvCacheDType.F32, request.CacheWindow);
        if (model is CudaQwen3MoeHybridTransformerModel moeHybrid)
        {
            // #2309: Qwen4Exp (not Edge0) stores F16 or Q8_0 per instance; every other configuration of this class keeps refusing quantized KV.
            if (moeHybrid.Config is { Architecture: Architecture.Qwen4Exp } && !moeHybrid.IsEdge0Host)
            {
                if (DotLLM.Server.Qwen4ExpKv.ApplyToModel(model, request.KeyText, request.ValueText, request.CacheWindow, out string? n) is { } refusal)
                    throw new NotSupportedException(refusal);
                if (n is not null) notice?.Invoke(n);
            }
            else
                CudaQwen3MoeHybridTransformerModel.ValidateKvStorage(request.Key ?? KvCacheDType.F32, request.Value ?? KvCacheDType.F32, request.CacheWindow);
        }
        if (model is DotLLM.Vulkan.VulkanQwen4ExpTransformerModel or DotLLM.Models.Architectures.Qwen4ExpTransformerModel)
        {   // the CPU model keeps the engine's quantized cache; ApplyToModel only refuses what would fail in the first forward (a quantized side next to an unquantized one)
            if (DotLLM.Server.Qwen4ExpKv.ApplyToModel(model, request.KeyText, request.ValueText, request.CacheWindow, out string? n) is { } refusal)
                throw new NotSupportedException(refusal);
            if (n is not null) notice?.Invoke(n);
        }
        if (model is CudaQwen3HybridDenseTransformerModel dense && (request.Key is not null || request.Value is not null))
            dense.ConfigureKvStorage(request.Key, request.Value);
        if (model is DotLLM.Vulkan.VulkanQwen3HybridDenseTransformerModel vkDense && (request.KeyText is not null || request.ValueText is not null))
            vkDense.ConfigureKvStorage(DotLLM.Vulkan.VulkanKvStorageExtensions.ParseOptions(request.KeyText, request.ValueText));
    }

    /// <summary>
    /// Effective KV format and size for the summary line of a hybrid-dense CUDA model, or null for other
    /// models. Bytes are the allocated size when known, else the estimate for <paramref name="cacheTokens"/>.
    /// </summary>
    public static (string Label, long Bytes, string Text)? Describe(IModel model, int cacheTokens)
    {
        if (model is DotLLM.Vulkan.VulkanQwen3HybridDenseTransformerModel vkDense)
        {
            string vkLabel = vkDense.KvStorage.ToString().ToLowerInvariant();
            long vkBytes = vkDense.KvBytesPerPosition * cacheTokens;
            return (vkLabel, vkBytes, $"KV {vkLabel} ({vkDense.KvBytesPerPosition / 1024.0:F0} KiB/token), {vkBytes / 1048576.0:F0} MiB");
        }

        if (model is not CudaQwen3HybridDenseTransformerModel dense) return null;
        long bytes = dense.KvAllocatedBytes > 0 ? dense.KvAllocatedBytes : dense.ComputeKvBytes(cacheTokens);
        string label = dense.KvStorageLabel;
        return (label, bytes, $"KV {label} (K:{dense.KvKeyStorage} V:{dense.KvValueStorage}), {bytes / 1048576.0:F0} MiB");
    }
}
