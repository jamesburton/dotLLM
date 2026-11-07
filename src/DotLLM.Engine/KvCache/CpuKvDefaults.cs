using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;

namespace DotLLM.Engine.KvCache;

/// <summary>Storage the engine picks for a CPU model's KV cache when the caller supplies no factory.</summary>
public enum CpuKvMode
{
    /// <summary>F16 rows read in place (half the bytes of F32; the default for models that support it, #978 / #1107 rule 1).</summary>
    F16,
    /// <summary>F32 rows: the exact reference and A/B baseline.</summary>
    F32,
    /// <summary>Q8_0 K and V (34 bytes per 32 elements, no F32 window) read in place with the int8 QK^T (#1120).</summary>
    Q8_0,
}

/// <summary>
/// The CPU engine's default KV storage (#978, #1120, #1107 rule 1), mirroring Vulkan's <c>DOTLLM_VK_KV</c>:
/// <c>DOTLLM_CPU_KV=f16</c> (default), <c>f32</c> (the A/B baseline) or <c>q8_0</c> (opt-in quantized KV). A model that
/// does not report <see cref="IModel.SupportsF16KvCache"/> keeps an F32 cache under <c>f16</c> (its cached reads take F32
/// pointers; Vulkan took the same per-architecture audit route in #1151). The CLI flags (<c>--cache-type-k/-v</c>) win over
/// the environment variable.
/// </summary>
public static class CpuKvDefaults
{
    /// <summary>Environment variable naming the default CPU KV storage: <c>f16</c>, <c>f32</c> or <c>q8_0</c>.</summary>
    public const string EnvVar = "DOTLLM_CPU_KV";

    /// <summary>Bytes of one Q8_0 KV row element on average (34 bytes per 32 elements).</summary>
    public const double Q8_0BytesPerElement = 34.0 / 32.0;

    /// <summary>
    /// Parses a storage name. Null / empty is <see cref="CpuKvMode.F16"/>; <c>f16</c>/<c>fp16</c>, <c>f32</c>/<c>fp32</c>,
    /// <c>q8_0</c>/<c>q8</c> are the accepted spellings (case-insensitive).
    /// </summary>
    /// <exception cref="ArgumentException">The name is none of those.</exception>
    public static CpuKvMode Parse(string? value)
    {
        string v = value?.Trim().ToLowerInvariant() ?? "";
        return v switch
        {
            "" or "f16" or "fp16" => CpuKvMode.F16,
            "f32" or "fp32" => CpuKvMode.F32,
            "q8_0" or "q8" => CpuKvMode.Q8_0,
            _ => throw new ArgumentException($"{EnvVar}='{value}' is not one of f16, f32, q8_0."),
        };
    }

    /// <summary>
    /// Tries to parse; an unknown name yields <see cref="CpuKvMode.F16"/> and the message in <paramref name="error"/>
    /// (a typo must never silently pin a format).
    /// </summary>
    public static bool TryParse(string? value, out CpuKvMode mode, out string? error)
    {
        error = null;
        try
        {
            mode = Parse(value);
            return true;
        }
        catch (ArgumentException ex)
        {
            mode = CpuKvMode.F16;
            error = ex.Message;
            return false;
        }
    }

    /// <summary>The mode the environment selects (<see cref="EnvVar"/>); an invalid value is ignored (F16) with <paramref name="error"/> set.</summary>
    public static CpuKvMode FromEnvironment(out string? error)
        => TryParse(Environment.GetEnvironmentVariable(EnvVar), out var mode, out error) ? mode : CpuKvMode.F16;

    /// <summary>The mode the environment selects; invalid values fall back to F16.</summary>
    public static CpuKvMode FromEnvironment() => FromEnvironment(out _);

    /// <summary>
    /// Resolves the explicit CLI texts (<c>--cache-type-k</c> / <c>-v</c>) to a mode when they name an unquantized
    /// storage the simple CPU cache stores (<c>f16</c> / <c>f32</c>, both sides agreeing or one side absent). Quantized
    /// names and mismatched sides return <see langword="false"/> (the quantized cache path handles them).
    /// </summary>
    public static bool TryFromExplicitTexts(string? keyText, string? valueText, out CpuKvMode mode)
    {
        mode = CpuKvMode.F16;
        string? k = Norm(keyText), v = Norm(valueText);
        if (k is null && v is null) return false;
        if (k is not null && v is not null && k != v) return false;
        string t = k ?? v!;
        if (t is "f16" or "fp16") { mode = CpuKvMode.F16; return true; }
        if (t is "f32" or "fp32") { mode = CpuKvMode.F32; return true; }
        return false;

        static string? Norm(string? s) => string.IsNullOrWhiteSpace(s) ? null : s.Trim().ToLowerInvariant();
    }

    /// <summary>The storage a <paramref name="model"/> actually gets under <paramref name="mode"/>: F16 only when it reads F16 rows.</summary>
    public static CpuKvMode Effective(IModel model, CpuKvMode mode)
        => mode == CpuKvMode.F16 && !model.SupportsF16KvCache ? CpuKvMode.F32 : mode;

    /// <summary>
    /// Creates the engine-default CPU KV cache for <paramref name="model"/> over <paramref name="geometry"/>:
    /// <see cref="SimpleKvCache"/> in F16 (when the model supports it) or F32, or a window-less Q8_0
    /// <see cref="QuantizedKvCache"/>.
    /// </summary>
    public static IKvCache Create(IModel model, KvGeometry geometry, int maxSeqLen, CpuKvMode mode) =>
        Effective(model, mode) switch
        {
            CpuKvMode.F16 => new SimpleKvCache(geometry, maxSeqLen, DType.Float16),
            CpuKvMode.Q8_0 => new QuantizedKvCache(geometry, maxSeqLen, KvCacheDType.Q8_0, KvCacheDType.Q8_0, windowSize: 0),
            _ => new SimpleKvCache(geometry, maxSeqLen, DType.Float32),
        };

    /// <summary>Creates the engine-default cache for <paramref name="model"/> with the mode the environment selects.</summary>
    public static IKvCache Create(IModel model, KvGeometry geometry, int maxSeqLen)
        => Create(model, geometry, maxSeqLen, FromEnvironment());

    /// <summary>Creates the engine-default cache from the model's own config geometry (compact sliding windows when the model honours them).</summary>
    public static IKvCache Create(IModel model, int maxSeqLen)
        => Create(model, KvGeometry.FromConfig(model.Config, model.SupportsCompactSlidingKv), maxSeqLen);

    /// <summary>Bytes per cached token for <paramref name="geometry"/> under <paramref name="mode"/> (K and V, every layer).</summary>
    public static long BytesPerToken(KvGeometry geometry, CpuKvMode mode)
    {
        long elems = 0;
        for (int i = 0; i < geometry.LayerCount; i++)
            elems += geometry.KvStrideOf(i);
        elems *= 2;
        return mode switch
        {
            CpuKvMode.F16 => elems * 2,
            CpuKvMode.Q8_0 => elems / 32 * 34,
            _ => elems * 4,
        };
    }

    /// <summary>User-facing label: <c>f16</c>, <c>f32</c> or <c>q8_0</c>.</summary>
    public static string Label(CpuKvMode mode) => mode switch
    {
        CpuKvMode.F16 => "f16",
        CpuKvMode.Q8_0 => "q8_0",
        _ => "f32",
    };
}
