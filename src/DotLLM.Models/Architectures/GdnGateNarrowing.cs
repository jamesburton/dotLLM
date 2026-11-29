using System.Runtime.CompilerServices;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Lossless F32 -> BF16 narrowing of the GDN <c>ssm_alpha</c>/<c>ssm_beta</c> gate projections (#2082). Bonsai 2.5 declares those tensors F32 although every
/// value is exactly BF16-representable (Bonsai 2 declared them BF16); storing them wider is an F32 store on a hot path (CLAUDE.md rule 1, #1107).
/// Shared by the Vulkan and CUDA hosts so the exactness rule and the conversion have one definition and one test.
/// </summary>
public static class GdnGateNarrowing
{
    /// <summary>True when every F32 word has a zero low half, i.e. the value is exactly a BF16 widened by a 16-bit shift.</summary>
    /// <param name="src">Host pointer to <paramref name="count"/> F32 values.</param>
    /// <param name="count">Element count.</param>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe bool IsExactlyBf16(nint src, long count)
    {
        uint* words = (uint*)src;
        for (long i = 0; i < count; i++)
            if ((words[i] & 0xFFFFu) != 0) return false;
        return true;
    }

    /// <summary>Narrows <paramref name="count"/> exactly-BF16 F32 values to BF16 (the high half of each word). Call only after <see cref="IsExactlyBf16"/>.</summary>
    public static unsafe void NarrowToBf16(nint src, ushort* dst, long count)
    {
        uint* words = (uint*)src;
        for (long i = 0; i < count; i++) dst[i] = (ushort)(words[i] >> 16);
    }

    /// <summary>Environment switch resolution shared by the hosts: <paramref name="defaultOn"/> unless the variable is set to the opposite of the default.</summary>
    public static bool EnvEnabled(string variable, bool defaultOn)
    {
        string? v = Environment.GetEnvironmentVariable(variable);
        return defaultOn ? v != "0" : v == "1";
    }

    /// <summary>Narrowing policy (#2082): <see cref="Auto"/> narrows only where the F32 gates would be staged anyway, so the default never costs device memory.</summary>
    public enum Mode
    {
        /// <summary>Variable unset: narrow an exactly-BF16 F32 gate only when the zero-copy host import (or direct storage) declined it.</summary>
        Auto,

        /// <summary><c>=1</c>: narrow every exactly-BF16 F32 gate, even one the import would have aliased (+ a device-local copy).</summary>
        Force,

        /// <summary><c>=0</c>: never narrow.</summary>
        Off,
    }

    /// <summary>Parses a tri-state environment value: <c>"1"</c> = <see cref="Mode.Force"/>, <c>"0"</c> = <see cref="Mode.Off"/>, anything else (including unset) = <see cref="Mode.Auto"/>.</summary>
    public static Mode ParseMode(string? value) => value switch { "1" => Mode.Force, "0" => Mode.Off, _ => Mode.Auto };

    /// <summary>
    /// The narrowing decision, separate from any device so it can be unit-tested. Only an F32 tensor with an even row length whose values are all exactly
    /// BF16 can narrow; then <see cref="Mode.Force"/> always does, <see cref="Mode.Auto"/> only when the import declined the F32 original, and
    /// <see cref="Mode.Off"/> never.
    /// </summary>
    /// <param name="mode">Policy.</param>
    /// <param name="isF32">The tensor is declared F32.</param>
    /// <param name="evenRowLength">The contraction axis is even (two BF16 per word).</param>
    /// <param name="exactlyBf16">Every value is exactly BF16 (<see cref="IsExactlyBf16"/>).</param>
    /// <param name="importAccepted">The zero-copy import / direct storage took the F32 tensor (it would be an alias, not a copy).</param>
    /// <returns>True to upload the tensor as BF16.</returns>
    public static bool ShouldNarrow(Mode mode, bool isF32, bool evenRowLength, bool exactlyBf16, bool importAccepted)
        => mode != Mode.Off && isF32 && evenRowLength && exactlyBf16 && (mode == Mode.Force || !importAccepted);
}
