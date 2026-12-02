using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Models.Gguf;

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

    /// <summary>One GDN gate tensor as the hosts see it before upload: declared type, row length, host bytes and element count.</summary>
    /// <param name="Qt">Declared quantization type.</param>
    /// <param name="RowLength">Elements per row (<c>Shape[0]</c>, the contraction dim).</param>
    /// <param name="HostPtr">Host pointer to the raw tensor bytes.</param>
    /// <param name="ElementCount">Total element count.</param>
    public readonly record struct GateTensor(QuantizationType Qt, int RowLength, nint HostPtr, long ElementCount);

    /// <summary>
    /// The policy's view of a GGUF gate tensor: the row length is the contraction dim <c>Shape[0]</c> (never <c>Shape[1]</c>, the output rows). Shared by the
    /// dense and MoE CUDA hosts so a swapped dimension is caught by one test (#2089).
    /// </summary>
    /// <param name="desc">The gate tensor descriptor.</param>
    /// <param name="hostPtr">Host pointer to its bytes (0 when the narrowing switch is off and the scan is skipped).</param>
    /// <returns>The tensor as the policy sees it.</returns>
    public static GateTensor GateOf(in GgufTensorDescriptor desc, nint hostPtr)
        => new(desc.QuantizationType, desc.Shape[0], hostPtr, desc.Shape.ElementCount);

    /// <summary>Upload dimensions of a gate tensor: output rows <c>Shape[1]</c> and contraction dim <c>Shape[0]</c>, in the (m, k) order the upload helpers take.</summary>
    /// <param name="desc">The gate tensor descriptor.</param>
    /// <returns>(m, k).</returns>
    public static (int M, int K) UploadDims(in GgufTensorDescriptor desc) => (desc.Shape[1], desc.Shape[0]);

    /// <summary>
    /// CUDA narrowing policy (#2082, #2089), shared by the dense and MoE hybrid hosts: true when narrowing is <paramref name="enabled"/> and BOTH gates
    /// are F32 with an even row length and every value exactly BF16. The pair narrows together or not at all (one BF16 widening routine serves both).
    /// The exactness scan is skipped when the cheap checks already fail.
    /// </summary>
    public static bool CanNarrowPair(bool enabled, in GateTensor alpha, in GateTensor beta)
        => enabled && CanNarrowOne(alpha) && CanNarrowOne(beta);

    private static bool CanNarrowOne(in GateTensor g)
        => g.Qt == QuantizationType.F32 && (g.RowLength & 1) == 0 && IsExactlyBf16(g.HostPtr, g.ElementCount);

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

    /// <summary>Outcome of the device-side narrowing attempt on a gate DirectStorage loaded into a transient buffer.</summary>
    public enum DirectResult
    {
        /// <summary>DirectStorage is off, declined the tensor, or the tensor is below its threshold: nothing was loaded.</summary>
        Declined,

        /// <summary>Loaded, every value was exactly BF16, and the narrowed BF16 buffer was produced (the transient F32 copy is freed).</summary>
        Narrowed,

        /// <summary>Loaded, but a value was not exactly BF16 (transient copy freed): the gate stays F32.</summary>
        Inexact,
    }

    /// <summary>What <see cref="Upload{TBuf}"/> did.</summary>
    public enum UploadKind
    {
        /// <summary>Kept as F32 through the normal upload (any tier).</summary>
        KeptF32,

        /// <summary>Kept as F32 because the zero-copy host import aliased it (costs no device memory).</summary>
        HostAliasKept,

        /// <summary>Narrowed on the host and staged (the F32 original was not going to be an alias).</summary>
        HostNarrowed,

        /// <summary>Loaded by DirectStorage into a transient device buffer and narrowed by a device kernel (no host copy).</summary>
        DirectNarrowed,

        /// <summary>DirectStorage is on but the transient load or the device narrowing could not run: the gate stays F32 in the persistent DirectStorage tier (never host-staged).</summary>
        DirectF32Kept,
    }

    /// <summary>Maps the device kernel's verdict (it produced a BF16 buffer only when its flag word stayed clear) to a <see cref="DirectResult"/>.</summary>
    public static DirectResult FromKernelVerdict(bool narrowedBufferProduced) => narrowedBufferProduced ? DirectResult.Narrowed : DirectResult.Inexact;

    /// <summary>The device-specific steps of one gate upload, so the policy that sequences them is testable without a device.</summary>
    /// <typeparam name="TBuf">The device buffer type.</typeparam>
    public interface IGateUploader<TBuf> where TBuf : class
    {
        /// <summary>DirectStorage into a transient device buffer, exactness check and BF16 narrowing on the device; frees the transient copy.</summary>
        DirectResult TryDirectNarrow(out TBuf? narrowed);

        /// <summary>The persistent DirectStorage tier (F32, unnarrowed); true when DirectStorage took the tensor. Only reached after <see cref="TryDirectNarrow"/> declined.</summary>
        bool TryDirectF32(out TBuf? kept);

        /// <summary>Offers the F32 tensor to the zero-copy host import only (never DirectStorage); true when it is aliased.</summary>
        bool TryHostAlias(out TBuf? alias);

        /// <summary>Host-side exactness check of the F32 source.</summary>
        bool IsExactlyBf16();

        /// <summary>Narrows on the host and uploads a staged BF16 copy (also counts the F32 source as staged).</summary>
        TBuf HostNarrow();

        /// <summary>The normal F32 upload; <paramref name="importTried"/> says the import tiers were already offered the tensor and must not be asked again.</summary>
        TBuf KeepF32(bool importTried);
    }

    /// <summary>
    /// The narrowing policy (#2082), device-free. Only an F32 tensor with an even row length can narrow. <see cref="Mode.Off"/> keeps F32;
    /// <see cref="Mode.Force"/> narrows an exactly-BF16 tensor on the host regardless of any import. <see cref="Mode.Auto"/> (the default) never costs device
    /// memory and never adds a host bounce: DirectStorage is tried first (transient load, device narrowing); a tensor the zero-copy host import aliases is
    /// kept as the alias; a tensor that would be staged anyway is narrowed on the host.
    /// </summary>
    /// <returns>The uploaded buffer.</returns>
    public static TBuf Upload<TBuf>(Mode mode, bool isF32, bool evenRowLength, IGateUploader<TBuf> u, out UploadKind kind) where TBuf : class
    {
        if (mode == Mode.Off || !isF32 || !evenRowLength)
        {
            kind = UploadKind.KeptF32;
            return u.KeepF32(importTried: false);
        }
        if (mode == Mode.Force)
        {
            if (u.IsExactlyBf16()) { kind = UploadKind.HostNarrowed; return u.HostNarrow(); }
            kind = UploadKind.KeptF32;
            return u.KeepF32(importTried: false);
        }

        // Auto
        switch (u.TryDirectNarrow(out var narrowed))
        {
            case DirectResult.Narrowed:
                kind = UploadKind.DirectNarrowed;
                return narrowed!;
            case DirectResult.Inexact:
                kind = UploadKind.KeptF32;
                return u.KeepF32(importTried: false);   // DirectStorage already took this tensor once; the normal path loads it persistently
        }
        // DirectStorage is enabled but the transient path could not run (declined, kernel/SPIR-V unavailable, dispatch unsupported): keep the tier, never bounce via the host.
        if (u.TryDirectF32(out var directKept))
        {
            kind = UploadKind.DirectF32Kept;
            return directKept!;
        }
        if (u.TryHostAlias(out var alias))
        {
            kind = UploadKind.HostAliasKept;
            return alias!;
        }
        if (u.IsExactlyBf16()) { kind = UploadKind.HostNarrowed; return u.HostNarrow(); }
        kind = UploadKind.KeptF32;
        return u.KeepF32(importTried: true);
    }
}
