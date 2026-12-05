using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// #2239 / #1107 rule 1: the MoE router (<c>ffn_gate_inp</c>) is stored as Q8_0 instead of F32 on every device (CPU, CUDA, Vulkan), read in place by the
/// Q8_0 GEMV/GEMM kernels, F32 accumulation. This is the ONE place that decides the format, so the three devices cannot disagree.
/// </summary>
/// <remarks>
/// <b>Toggle.</b> <c>DOTLLM_MOE_ROUTER=f32</c> keeps the F32 router on all three devices (A/B and fallback). <c>q8_0</c> (default) narrows. Vulkan additionally accepts
/// <c>f16</c> / <c>bf16</c> (diagnostic formats; <c>DOTLLM_VK_MOE_ROUTER</c> is the legacy spelling). Q8_0 needs a hidden size that is a multiple of 32, else F32.
/// <para/>
/// <b>Opt-in per host.</b> Only the hosts that were validated (Qwen3.5/3.6 MoE hybrid, LFM2-MoE, qwen4exp and their MTP heads, on every device, including layers the Vulkan
/// hybrid places on the CPU) ask for the narrow router; the generic MoE hosts (Mixtral, Qwen3-MoE, gpt-oss, OLMoE) keep F32.
/// <para/>
/// <b>Activation contract.</b> The weight bytes are the same on every device (<see cref="Quantize.FromFloat32(ReadOnlySpan{float}, long, QuantizationType)"/>).
/// CPU: the F32 activation row is quantized to Q8_0 per 32-block and dotted in integers (<c>MatMul.GemmQ8_0</c>), the same arithmetic as the Vulkan Q8_1 decode path.
/// Vulkan: 1-row decode and 2..8-row verify read the Q8_1 row the fused norm already produced; wider prefill reads F32 or F16 activations.
/// CUDA: F32 activations x Q8_0 weights (the F32-in kernel), the most accurate of the three; that is the only difference between devices.
/// </remarks>
public static unsafe class MoeRouterNarrowing
{
    /// <summary>Env var that selects the router format on every device.</summary>
    public const string EnvVar = "DOTLLM_MOE_ROUTER";

    /// <summary>Test / probe override of the environment (null = read the environment).</summary>
    public static QuantizationType? FormatOverride { get; set; }

    /// <summary>Router storage format for a layer of hidden size <paramref name="hiddenSize"/>: Q8_0 by default, F32 on opt-out or when <c>hidden % 32 != 0</c>.</summary>
    public static QuantizationType Resolve(int hiddenSize)
    {
        var qt = FormatOverride ?? ParseEnv();
        if (qt == QuantizationType.Q8_0 && (hiddenSize & 31) != 0) return QuantizationType.F32;
        if (qt == QuantizationType.F16 && (hiddenSize & 1) != 0) return QuantizationType.F32;
        return qt;
    }

    private static QuantizationType ParseEnv()
    {
        string? v = Environment.GetEnvironmentVariable(EnvVar) ?? Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER");
        return v?.ToLowerInvariant() switch
        {
            "f32" => QuantizationType.F32,
            "f16" => QuantizationType.F16,
            "bf16" => QuantizationType.BF16,
            _ => QuantizationType.Q8_0,
        };
    }

    /// <summary>Host Q8_0 copy of an F32 router, in 64-byte aligned native memory; freed by its finalizer.</summary>
    public sealed class Q8Router
    {
        /// <summary>Pointer to <c>[experts, hidden/32]</c> Q8_0 blocks (34 bytes each).</summary>
        public nint Pointer { get; private set; }
        /// <summary>Bytes held.</summary>
        public long Bytes { get; }

        internal Q8Router(ReadOnlySpan<float> gate, int numExperts, int hidden)
        {
            long elems = (long)numExperts * hidden;
            byte[] packed = Quantize.FromFloat32(gate, elems, QuantizationType.Q8_0);
            Bytes = packed.Length;
            Pointer = (nint)NativeMemory.AlignedAlloc((nuint)packed.Length, 64);
            packed.AsSpan().CopyTo(new Span<byte>((void*)Pointer, packed.Length));
        }

        /// <summary>Releases the native copy.</summary>
        ~Q8Router()
        {
            if (Pointer != 0) { NativeMemory.AlignedFree((void*)Pointer); Pointer = 0; }
        }
    }

    /// <summary>
    /// The Q8_0 host router for the F32 router <paramref name="gate"/> (built once into <paramref name="slot"/>, owned by the layer's weights), or 0 when the F32 router
    /// is selected (<see cref="Resolve"/>) or the router is absent. Pass the result as <c>gateWeightsQ8</c> to <see cref="MoeSwiGluMlp.Route"/>.
    /// </summary>
    public static nint GetQ8(ReadOnlySpan<float> gate, int numExperts, int hidden, ref Q8Router? slot)
    {
        if (gate.Length < (long)numExperts * hidden || Resolve(hidden) != QuantizationType.Q8_0) return 0;
        var r = Volatile.Read(ref slot);
        if (r is null)
        {
            var built = new Q8Router(gate, numExperts, hidden);
            r = Interlocked.CompareExchange(ref slot, built, null) ?? built;   // a losing racer's copy is freed by its finalizer
        }
        return r.Pointer;
    }
}
