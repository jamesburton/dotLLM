using System.Runtime.CompilerServices;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Lossless F32 -> BF16 narrowing of the GDN <c>ssm_alpha</c>/<c>ssm_beta</c> gate projections (#2082). Bonsai 2.5 declares those tensors F32 although every
/// value is exactly BF16-representable (Bonsai 2 declared them BF16); storing them wider is an F32 store on a hot path (CLAUDE.md rule 1, #1107).
/// Shared by the Vulkan and CUDA hosts so the exactness rule and the conversion have one definition and one test.
/// </summary>
internal static class GdnGateNarrowing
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
}
