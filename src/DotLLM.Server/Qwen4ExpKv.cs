using DotLLM.Core.Configuration;
using DotLLM.Core.Models;

namespace DotLLM.Server;

/// <summary>The K/V element format a qwen4exp GPU host stores per instance (#2309).</summary>
public enum Qwen4ExpKvFormat
{
    /// <summary>F16 rows (the default).</summary>
    F16,
    /// <summary>Q8_0 blocks, read in place by the QSA kernels (CUDA 34-byte, Vulkan 36-byte blocks).</summary>
    Q8_0,
}

/// <summary>
/// <c>--cache-type-k/-v</c> (and <c>--kv-quant-k/-v</c>) for Qwen4-35B-A3B (<c>qwen4exp</c>) on every backend (#2309), through the same per-instance route TurboQuant
/// uses (#2299): the request is decided here from the raw flag text, sizes the load plan (<see cref="DeviceModelLoader"/>), and is applied to the loaded instance by
/// <see cref="ApplyToModel"/> (<c>ConfigureKvStorage</c>), never through a process-wide switch.
/// <para>
/// <b>Precedence with the legacy environment variables</b> (<c>DOTLLM_CUDA_QWEN4EXP_KV</c>, <c>DOTLLM_VK_QWEN4EXP_KV</c>): a flag that was given wins, the variable is
/// then not read, and a one-line notice (<see cref="PrecedenceNotice"/>) names the variable when it disagrees. With no flag the variable applies as before.
/// </para>
/// <para>
/// <b>What each backend honours</b>: CUDA and Vulkan store F16 or Q8_0 on BOTH sides (q4_0, a K/V pair that differs, and <c>--cache-window</c> are refused by name; there are
/// no kernels for them); the CPU runs the engine's quantized cache, so q8_0 and q4_0 (also mixed with each other) and a window work, but a quantized side next to an
/// unquantized one is refused up front instead of failing in the first forward. Edge0 hosts are unchanged: a GPU Edge0 host refuses a quantized request.
/// </para>
/// </summary>
public static class Qwen4ExpKv
{
    /// <summary>The legacy CUDA variable (<c>f16</c> | <c>q8_0</c>), read only when no flag was given.</summary>
    public const string CudaEnvVar = "DOTLLM_CUDA_QWEN4EXP_KV";

    /// <summary>The legacy Vulkan variable (<c>f32</c> | <c>f16</c> | <c>q8_0</c>), read only when no flag was given.</summary>
    public const string VulkanEnvVar = "DOTLLM_VK_QWEN4EXP_KV";

    /// <summary>The K/V format a Vulkan qwen4exp load stores when no flag and no environment variable names one (#2299, James 2026-12-18).</summary>
    public const string VulkanDefaultFormat = "tq8";

    /// <summary>The legacy Vulkan attention switch; <c>0</c> turns the QSA kernels off, which only an F32 cache can serve.</summary>
    public const string VulkanQsaEnvVar = "DOTLLM_VK_QWEN4EXP_QSA";

    /// <summary>
    /// The default K/V flag value (<see cref="VulkanDefaultFormat"/>, both sides) for a Vulkan qwen4exp load, or null when the default does not apply (#2299). It applies only to
    /// Qwen4-35B-A3B on an EXPLICIT Vulkan backend with neither a K nor a V flag, no <c>DOTLLM_VK_QWEN4EXP_KV</c>, QSA not switched off, no <c>--cache-window</c>, no draft
    /// model and not an Edge0 skeleton: every one of those would either be an explicit choice or a TurboQuant refusal. CUDA, CPU and an <c>auto</c> device keep F16 (the CUDA
    /// grid is to be re-measured; <c>auto</c> is decided after the load). An explicit <c>--cache-type f16</c> is a flag, so it wins.
    /// </summary>
    /// <param name="config">The model configuration.</param>
    /// <param name="backend">The backend the device flag names.</param>
    /// <param name="keyText">The K flag as given (any synonym), or null.</param>
    /// <param name="valueText">The V flag as given, or null.</param>
    /// <param name="cacheWindow">The <c>--cache-window</c> value.</param>
    /// <param name="hasDraftModel">Whether <c>--speculative-model</c> was given.</param>
    /// <param name="isEdge0">Whether the checkpoint is an Edge0 skeleton.</param>
    /// <param name="vulkanKvEnv">The value of <see cref="VulkanEnvVar"/>, or null when unset.</param>
    /// <param name="qsaEnv">The value of <see cref="VulkanQsaEnvVar"/>, or null when unset.</param>
    /// <returns>The format text for both sides, or null.</returns>
    public static string? DefaultFormat(ModelConfig config, KvBackendKind backend, string? keyText, string? valueText, int cacheWindow,
        bool hasDraftModel, bool isEdge0, string? vulkanKvEnv, string? qsaEnv)
    {
        ArgumentNullException.ThrowIfNull(config);
        if (config.Architecture != Architecture.Qwen4Exp || backend != KvBackendKind.Vulkan || isEdge0) return null;
        if (!string.IsNullOrWhiteSpace(keyText) || !string.IsNullOrWhiteSpace(valueText)) return null;
        if (vulkanKvEnv is not null || qsaEnv == "0" || cacheWindow > 0 || hasDraftModel) return null;
        return VulkanDefaultFormat;
    }

    /// <summary>The load-time line that names the chosen default and how to get F16 back.</summary>
    public static string DefaultNotice => DefaultNoticeFor(auto: false);

    /// <summary>The notice; <paramref name="auto"/> says the Vulkan backend was reached through <c>--device auto</c> (or no device).</summary>
    /// <param name="auto">Whether the device was resolved by <c>auto</c>.</param>
    /// <returns>The line.</returns>
    public static string DefaultNoticeFor(bool auto) =>
        $"KV cache: Qwen4-35B-A3B on Vulkan{(auto ? " (--device auto resolved to Vulkan)" : "")} defaults to {VulkanDefaultFormat} (TurboQuant 8-bit, 0.52x the F16 bytes, KL inside the gate, F16 speed; #2299). " +
        $"Pass --cache-type-k f16 --cache-type-v f16 (or set {VulkanEnvVar}=f16) for F16.";

    /// <summary>The default format, reading the two environment variables.</summary>
    public static string? DefaultFormat(ModelConfig config, KvBackendKind backend, string? keyText, string? valueText, int cacheWindow, bool hasDraftModel, bool isEdge0)
        => DefaultFormat(config, backend, keyText, valueText, cacheWindow, hasDraftModel, isEdge0,
            Environment.GetEnvironmentVariable(VulkanEnvVar), Environment.GetEnvironmentVariable(VulkanQsaEnvVar));

    /// <summary>Whether <paramref name="device"/> is <c>auto</c> or unset, so the backend is only known once the load has resolved it.</summary>
    /// <param name="device">The raw device flag.</param>
    /// <returns>True for auto / no device.</returns>
    public static bool IsAutoDevice(string? device)
        => string.IsNullOrWhiteSpace(device) || (DeviceSpec.TryParse(device, out var spec, out _) && spec.Kind == DeviceKind.Auto);

    /// <summary>The backend an explicit <c>--device</c> value names; <see cref="KvBackendKind.Unknown"/> for <c>auto</c> or an unparseable value.</summary>
    /// <param name="device">The raw device flag.</param>
    /// <returns>The backend.</returns>
    public static KvBackendKind BackendOfDevice(string? device)
        => !string.IsNullOrWhiteSpace(device) && DeviceSpec.TryParse(device, out var spec, out _)
            ? spec.Kind switch { DeviceKind.Cpu => KvBackendKind.Cpu, DeviceKind.Cuda => KvBackendKind.Cuda, DeviceKind.Vulkan => KvBackendKind.Vulkan, _ => KvBackendKind.Unknown }
            : KvBackendKind.Unknown;

    private static bool TryParse(string? text, out KvCacheDType? dtype)
    {
        dtype = null;
        if (string.IsNullOrWhiteSpace(text)) return true;
        try { dtype = KvCacheConfig.ParseDType(text.Trim()); return true; }
        catch (ArgumentException) { return false; }   // the flag parser reports a bad value
    }

    /// <summary>
    /// Decides a qwen4exp K/V request from the raw flag text. Null = nothing to refuse. <paramref name="format"/> is the GPU format the request selects (Q8_0 on both
    /// sides, F16 for an explicit unquantized request), null when no flag was given, the request is TurboQuant (its own path) or a value does not parse.
    /// </summary>
    /// <param name="keyText">The K flag as given, or null.</param>
    /// <param name="valueText">The V flag as given, or null.</param>
    /// <param name="cacheWindow">The <c>--cache-window</c> value.</param>
    /// <param name="backend">The backend; <see cref="KvBackendKind.Unknown"/> (an <c>auto</c> device before the load) skips the GPU-only rules, which the post-load pass repeats.</param>
    /// <param name="isEdge0">Whether the checkpoint is an Edge0 skeleton.</param>
    /// <param name="format">The selected GPU format.</param>
    /// <returns>The refusal, or null.</returns>
    public static string? Refusal(string? keyText, string? valueText, int cacheWindow, KvBackendKind backend, bool isEdge0, out Qwen4ExpKvFormat? format)
    {
        format = null;
        if (!TryParse(keyText, out var kd) || !TryParse(valueText, out var vd)) return null;
        if (kd is null && vd is null) return null;
        if (kd == KvCacheDType.TurboQuant || vd == KvCacheDType.TurboQuant) return null;

        static bool Quantized(KvCacheDType? d) => d is KvCacheDType.Q8_0 or KvCacheDType.Q4_0;
        static string Label(KvCacheDType? d, string? text) => d is null ? "unset (f16)" : string.IsNullOrWhiteSpace(text) ? d.ToString()! : text.Trim();

        if (Quantized(kd) != Quantized(vd))
            return $"Qwen4-35B-A3B needs K and V in the same family (both quantized, or both f16): got K={Label(kd, keyText)}, V={Label(vd, valueText)}. " +
                   "Pass --cache-type-k and --cache-type-v together (q8_0 / q8_0, or f16 / f16).";

        bool gpu = backend is KvBackendKind.Cuda or KvBackendKind.Vulkan;
        if (gpu)
        {
            if (Quantized(kd) && isEdge0)
                return "Quantized KV (--cache-type-k/-v q8_0) is not supported for the Edge0 latent-MoE qwen4exp host on a GPU: it stores F16 K/V (quantized KV is not validated for Edge0).";
            if (kd == KvCacheDType.Q4_0 || vd == KvCacheDType.Q4_0)
                return "Qwen4-35B-A3B on a GPU stores K/V as F16 or q8_0: there are no q4_0 K/V kernels for its QSA layers. Use --cache-type-k q8_0 --cache-type-v q8_0, or --device cpu for q4_0.";
            if (Quantized(kd) && kd != vd)
                return $"Qwen4-35B-A3B on a GPU stores one K/V format on both sides: got K={Label(kd, keyText)}, V={Label(vd, valueText)}. Pass q8_0 for both (or f16 for both).";
            if (cacheWindow > 0)
                return "--cache-window is not supported for Qwen4-35B-A3B on a GPU: its K/V is one format (f16 or q8_0), with no full-precision window.";
        }

        format = kd == KvCacheDType.Q8_0 && vd == KvCacheDType.Q8_0 ? Qwen4ExpKvFormat.Q8_0 : Qwen4ExpKvFormat.F16;
        return null;
    }

    /// <summary>
    /// The one-line notice for a flag that overrides a legacy environment variable, or null when the variable is unset or selects the same format. The variable is
    /// compared by its normalised value, never parsed strictly: an invalid legacy value is overridden too.
    /// </summary>
    /// <param name="backend">The backend (picks the variable).</param>
    /// <param name="format">The format the flag selected.</param>
    /// <param name="envValue">The variable's value, or null when unset.</param>
    /// <returns>The notice, or null.</returns>
    public static string? PrecedenceNotice(KvBackendKind backend, Qwen4ExpKvFormat format, string? envValue)
    {
        string name = backend == KvBackendKind.Vulkan ? VulkanEnvVar : CudaEnvVar;
        if (string.IsNullOrWhiteSpace(envValue)) return null;
        string env = envValue.Trim().ToLowerInvariant();
        string normalised = env switch { "q8" => "q8_0", "fp32" or "float32" => "f32", _ => env };
        string flag = format == Qwen4ExpKvFormat.Q8_0 ? "q8_0" : "f16";
        if (normalised == flag) return null;
        return $"--cache-type-k/-v {flag} selects {flag} K/V and overrides {name}={envValue.Trim()} (legacy; ignored while the flag is given).";
    }

    /// <summary>
    /// Applies a qwen4exp K/V request to the loaded <paramref name="model"/>: re-checks the refusal rules against the backend it really landed on, then sets the
    /// instance format on the CUDA or Vulkan host (idempotent after the load plan already fixed it; an Edge0 host and the CPU model are left alone). No-op for
    /// any other architecture or when no flag was given.
    /// </summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="keyText">The K flag as given, or null.</param>
    /// <param name="valueText">The V flag as given, or null.</param>
    /// <param name="cacheWindow">The <c>--cache-window</c> value.</param>
    /// <param name="notice">The precedence notice (a flag overriding a set legacy variable), or null.</param>
    /// <returns>The refusal, or null when the request is applied (or nothing applies).</returns>
    public static string? ApplyToModel(IModel model, string? keyText, string? valueText, int cacheWindow, out string? notice)
    {
        ArgumentNullException.ThrowIfNull(model);
        notice = null;
        if (model.Config is not { Architecture: Architecture.Qwen4Exp }) return null;
        var backend = TurboQuantKvSupport.BackendOf(model);
        bool isEdge0 = (model as IInPlaceTurboQuantPreparable)?.IsEdge0Host == true;
        if (Refusal(keyText, valueText, cacheWindow, backend, isEdge0, out var format) is { } refusal) return refusal;
        if (format is not { } fmt || isEdge0) return null;
        try
        {
            switch (model)
            {
                case DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel cuda:
                    cuda.ConfigureKvStorage(fmt == Qwen4ExpKvFormat.Q8_0);
                    notice = PrecedenceNotice(KvBackendKind.Cuda, fmt, Environment.GetEnvironmentVariable(CudaEnvVar));
                    break;
                case DotLLM.Vulkan.VulkanQwen4ExpTransformerModel vk:
                    vk.ConfigureKvStorage(fmt == Qwen4ExpKvFormat.Q8_0 ? DotLLM.Vulkan.VulkanKvStorage.Q8_0 : DotLLM.Vulkan.VulkanKvStorage.F16);
                    notice = PrecedenceNotice(KvBackendKind.Vulkan, fmt, Environment.GetEnvironmentVariable(VulkanEnvVar));
                    break;
            }
        }
        catch (Exception e) when (e is NotSupportedException or InvalidOperationException)
        {
            return e.Message;
        }
        return null;
    }
}
