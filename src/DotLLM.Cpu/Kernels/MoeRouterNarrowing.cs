using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using DotLLM.Core.Configuration;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// #2239 / #1107 rule 1: the MoE router (<c>ffn_gate_inp</c>) is stored <b>BF16 by default</b> on every device (CPU, CUDA, Vulkan) when that is lossless, read in place, F32 activations and
/// F32 accumulation. Q8_0 (and F16) are opt-in / diagnostic formats; F32 is the A/B toggle. This is the ONE place that decides the format, so the three devices cannot disagree.
/// </summary>
/// <remarks>
/// <b>Default.</b> BF16 iff every F32 router value is exactly a BF16 widened by a 16-bit shift (the Qwen4-35B-A3B GGUF: 100% of its values), so nothing is rounded; a router that would round
/// keeps F32 and needs an explicit opt-in. <b>Toggle.</b> <c>DOTLLM_MOE_ROUTER</c> (legacy <c>DOTLLM_VK_MOE_ROUTER</c>): <c>f32</c>, <c>bf16</c> / <c>f16</c> (force by rounding), <c>q8_0</c> (needs
/// <c>hidden % 32 == 0</c>). Measured evidence: docs/PRECISION.md section 7a (0 expert-set flips on identical input and unchanged KL for BF16; Q8_0 flips ~4%).
/// <para/>
/// <b>Opt-in per host.</b> Only the hosts that were validated (Qwen3.5/3.6 MoE hybrid, LFM2-MoE, qwen4exp and their MTP heads, on every device, including layers the Vulkan
/// hybrid places on the CPU) ask for the narrow router; the generic MoE hosts (Mixtral, Qwen3-MoE, gpt-oss, OLMoE) keep F32.
/// <para/>
/// <b>Activation contract (one for every format, row count and device).</b> F32 activations, weights widened in registers, F32 accumulation: CPU <c>MatMul.GemmBf16</c> / <see cref="GemmF32Act"/> (Q8_0),
/// CUDA <c>moe_router_bf16_f32in</c> / <c>moe_router_q8_0_f32in</c>, Vulkan the F32-in GEMV / GEMM kernels.
/// </remarks>
public static unsafe class MoeRouterNarrowing
{
    /// <summary>Env var that selects the router format on every device.</summary>
    public const string EnvVar = "DOTLLM_MOE_ROUTER";

    /// <summary>Test / probe override of the environment (null = read the environment).</summary>
    public static QuantizationType? FormatOverride { get => s_override; set => s_override = value; }

    // Thread-local so a test that forces a format cannot change what a concurrently running test on another thread resolves (the formats are only resolved on the loading / calling thread, never on pool workers).
    [ThreadStatic] private static QuantizationType? s_override;

    /// <summary>
    /// Router storage format for a layer of hidden size <paramref name="hiddenSize"/> whose F32 router is <paramref name="gate"/>.
    /// <b>Default: BF16 when lossless</b> (every F32 value is exactly a BF16 widened by a 16-bit shift, as in the Qwen4-35B-A3B GGUF: 100% of the router values), else F32
    /// (a router that would round on narrowing keeps F32 and needs an explicit opt-in or a sign-off). An explicit <c>DOTLLM_MOE_ROUTER</c> / <see cref="FormatOverride"/> wins:
    /// <c>f32</c>, <c>bf16</c> (round to nearest even), <c>f16</c>, <c>q8_0</c> (needs <c>hidden % 32 == 0</c>, else F32). BF16 and F16 need an even hidden size.
    /// </summary>
    public static QuantizationType Resolve(int hiddenSize, ReadOnlySpan<float> gate = default)
    {
        var qt = FormatOverride ?? ParseEnv();
        return ResolveKnown(hiddenSize, qt, qt is null && (hiddenSize & 1) == 0 && !gate.IsEmpty && IsExactlyBf16(gate));
    }

    /// <summary><see cref="Resolve"/> for a caller that already knows whether its router is exactly BF16 (the scan is done once per layer, the env is re-read per call so tests can A/B).</summary>
    public static QuantizationType ResolveWithExactness(int hiddenSize, bool routerIsExactlyBf16) => ResolveKnown(hiddenSize, FormatOverride ?? ParseEnv(), routerIsExactlyBf16);

    private static QuantizationType ResolveKnown(int hiddenSize, QuantizationType? qt, bool exact)
    {
        if (qt is null) return (hiddenSize & 1) == 0 && exact ? QuantizationType.BF16 : QuantizationType.F32;
        if (qt == QuantizationType.Q8_0 && (hiddenSize & 31) != 0) return QuantizationType.F32;
        if (qt is QuantizationType.F16 or QuantizationType.BF16 && (hiddenSize & 1) != 0) return QuantizationType.F32;
        return qt.Value;
    }

    /// <summary>True when every F32 value has a zero low half, i.e. is exactly a BF16 widened by a 16-bit shift (the lossless-narrowing test).</summary>
    public static bool IsExactlyBf16(ReadOnlySpan<float> values)
    {
        ReadOnlySpan<uint> words = System.Runtime.InteropServices.MemoryMarshal.Cast<float, uint>(values);
        for (int i = 0; i < words.Length; i++)
            if ((words[i] & 0xFFFFu) != 0) return false;
        return true;
    }

    private static QuantizationType? ParseEnv() => ParseEnvValue(Environment.GetEnvironmentVariable(EnvVar) ?? Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER"));

    /// <summary>Maps a <c>DOTLLM_MOE_ROUTER</c> value to a format (null = unset / unknown = the default). Pure, so it can be tested without touching the process environment.</summary>
    public static QuantizationType? ParseEnvValue(string? v)
    {
        return v?.ToLowerInvariant() switch
        {
            "f32" => QuantizationType.F32,
            "f16" => QuantizationType.F16,
            "bf16" => QuantizationType.BF16,
            "q8_0" or "q8" => QuantizationType.Q8_0,
            _ => null,   // unset / unknown: the default (BF16 when lossless)
        };
    }

    /// <summary>Round-to-nearest-even F32 to BF16 (little-endian words); exact when every value is already a BF16 widened (<see cref="IsExactlyBf16"/>).</summary>
    public static byte[] ToBf16(ReadOnlySpan<float> src, long n)
    {
        var dst = new byte[n * 2];
        for (long i = 0; i < n; i++)
        {
            uint b = BitConverter.SingleToUInt32Bits(src[(int)i]);
            ushort h = float.IsNaN(src[(int)i]) ? (ushort)0x7FC0 : (ushort)((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
            dst[2 * i] = (byte)h; dst[2 * i + 1] = (byte)(h >> 8);
        }
        return dst;
    }

    /// <summary>Host narrow copy of an F32 router, in 64-byte aligned native memory; freed by its finalizer.</summary>
    public sealed class Q8Router
    {
        /// <summary>Pointer to <c>[experts, hidden/32]</c> Q8_0 blocks (34 bytes each).</summary>
        public nint Pointer { get; private set; }
        /// <summary>Bytes held.</summary>
        public long Bytes { get; }

        internal Q8Router(ReadOnlySpan<float> gate, int numExperts, int hidden, QuantizationType qt = QuantizationType.Q8_0)
        {
            long elems = (long)numExperts * hidden;
            byte[] packed = qt == QuantizationType.BF16 ? ToBf16(gate, elems) : Quantize.FromFloat32(gate, elems, qt);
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
    /// <c>logits[t, e] = W_q8_0[e, :] . x_f32[t, :]</c> for <paramref name="tokens"/> rows: F32 activations, int8 weights widened in registers, F32 accumulate (the same contract as the
    /// CUDA and Vulkan kernels, so a token gets the same router arithmetic at every row count). Split over expert rows when a pool is given; every (token, expert) dot is independent,
    /// so the result does not depend on the split.
    /// </summary>
    public static void GemmF32Act(nint routerQ8, float* x, float* logits, int numExperts, int hidden, int tokens, DotLLM.Cpu.Threading.ComputeThreadPool? pool)
    {
        if (pool is null || numExperts < 64) { Rows(routerQ8, x, logits, numExperts, hidden, tokens, 0, numExperts); return; }
        var ctx = new Ctx { W = routerQ8, X = x, Y = logits, E = numExperts, H = hidden, T = tokens };
        pool.Dispatch((nint)(&ctx), &Worker);
    }

    private struct Ctx { public nint W; public float* X; public float* Y; public int E, H, T; }

    private static void Worker(nint p, int threadIdx, int threadCount)
    {
        ref var c = ref System.Runtime.CompilerServices.Unsafe.AsRef<Ctx>((void*)p);
        DotLLM.Cpu.Threading.ComputeThreadPool.PartitionRange(c.E, threadIdx, threadCount, out int s, out int e);
        Rows(c.W, c.X, c.Y, c.E, c.H, c.T, s, e);
    }

    private static void Rows(nint w, float* x, float* y, int numExperts, int hidden, int tokens, int e0, int e1)
    {
        int nb = hidden / 32;
        for (int e = e0; e < e1; e++)
        {
            byte* row = (byte*)w + (long)e * nb * 34;
            for (int t = 0; t < tokens; t++)
            {
                float* xt = x + (long)t * hidden;
                float acc = 0f;
                if (CpuFeatures.Vector256Accelerated)
                {
                    var accV = Vector256<float>.Zero;
                    for (int b = 0; b < nb; b++)
                    {
                        byte* blk = row + b * 34;
                        var dv = Vector256.Create((float)Unsafe.ReadUnaligned<Half>(blk));
                        var q = Vector256.Load((sbyte*)(blk + 2));
                        var (sl, sh) = Vector256.Widen(q);                 // 2 x Vector256<short>
                        var (i0, i1) = Vector256.Widen(sl); var (i2, i3) = Vector256.Widen(sh);
                        float* xb = xt + b * 32;
                        var p = Vector256.ConvertToSingle(i0) * Vector256.Load(xb);
                        p = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(i1), Vector256.Load(xb + 8), p);
                        p = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(i2), Vector256.Load(xb + 16), p);
                        p = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(i3), Vector256.Load(xb + 24), p);
                        accV = Vector256.FusedMultiplyAdd(dv, p, accV);
                    }
                    acc = Vector256.Sum(accV);
                }
                else
                {
                    for (int b = 0; b < nb; b++)
                    {
                        byte* blk = row + b * 34;
                        float d = (float)Unsafe.ReadUnaligned<Half>(blk);
                        sbyte* q = (sbyte*)(blk + 2);
                        float s = 0f;
                        for (int j = 0; j < 32; j++) s += q[j] * xt[b * 32 + j];
                        acc += d * s;
                    }
                }
                y[(long)t * numExperts + e] = acc;
            }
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

    /// <summary>
    /// The BF16 host router for the F32 router <paramref name="gate"/> (built once into <paramref name="slot"/>; 1 MiB per Qwen4-35B layer instead of 2), or 0 when another format
    /// is resolved (<see cref="Resolve"/>: F32 / Q8_0 / F16, or a router that is not exactly BF16 under the default). Read in place by <c>MatMul.GemmBf16</c>
    /// (F32 activations, weights widened in registers, F32 accumulate) via <see cref="MoeSwiGluMlp.Route"/>'s <c>gateWeightsBf16</c>. <paramref name="decided"/> caches the
    /// exactness verdict (0 = not scanned, 1 = exactly BF16, 2 = not); the format itself is re-resolved per call so the exactness scan runs once per layer, not once per forward.
    /// </summary>
    public static nint GetBf16(ReadOnlySpan<float> gate, int numExperts, int hidden, ref Q8Router? slot, ref int decided)
    {
        if (gate.Length < (long)numExperts * hidden) return 0;
        int d = Volatile.Read(ref decided);
        if (d == 0) { d = IsExactlyBf16(gate.Slice(0, numExperts * hidden)) ? 1 : 2; Volatile.Write(ref decided, d); }
        if (ResolveWithExactness(hidden, d == 1) != QuantizationType.BF16) return 0;
        var r = Volatile.Read(ref slot);
        if (r is null)
        {
            var built = new Q8Router(gate, numExperts, hidden, QuantizationType.BF16);
            r = Interlocked.CompareExchange(ref slot, built, null) ?? built;
        }
        return r.Pointer;
    }
}
