using System.Runtime.CompilerServices;

namespace DotLLM.Core.Constraints;

/// <summary>
/// Compact bit vector over the full vocabulary for constrained decoding.
/// Uses managed <c>long[]</c> — this is a transient constraint mask, not tensor data.
/// A 128K vocabulary requires only 16KB.
/// </summary>
public struct TokenMask
{
    private readonly long[] _bits;

    /// <summary>
    /// Creates a token mask for a vocabulary of the given size.
    /// All tokens are initially disallowed.
    /// </summary>
    /// <param name="vocabSize">Total vocabulary size.</param>
    public TokenMask(int vocabSize)
    {
        _bits = new long[(vocabSize + 63) / 64];
    }

    /// <summary>Marks a token as allowed.</summary>
    /// <param name="tokenId">Token ID to allow.</param>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Allow(int tokenId)
    {
        _bits[tokenId >> 6] |= 1L << (tokenId & 63);
    }

    /// <summary>Marks a token as disallowed.</summary>
    /// <param name="tokenId">Token ID to disallow.</param>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Disallow(int tokenId)
    {
        _bits[tokenId >> 6] &= ~(1L << (tokenId & 63));
    }

    /// <summary>Checks whether a token is allowed.</summary>
    /// <param name="tokenId">Token ID to check.</param>
    /// <returns>True if the token is allowed.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly bool IsAllowed(int tokenId)
    {
        return (_bits[tokenId >> 6] & (1L << (tokenId & 63))) != 0;
    }

    /// <summary>Marks all tokens as allowed.</summary>
    public void AllowAll()
    {
        Array.Fill(_bits, ~0L);
    }

    /// <summary>Marks all tokens as disallowed.</summary>
    public void DisallowAll()
    {
        Array.Clear(_bits);
    }

    /// <summary>
    /// Whether exactly one token is allowed, and which (issue #2290: a forced token needs no model call). Stops at the second set bit.
    /// </summary>
    /// <param name="tokenId">The only allowed token; -1 when the mask allows none or several.</param>
    /// <returns>True when exactly one token is allowed.</returns>
    public readonly bool TryGetSingle(out int tokenId)
    {
        tokenId = -1;
        int found = -1;
        for (int w = 0; w < _bits.Length; w++)
        {
            long bits = _bits[w];
            if (bits == 0) continue;
            if (found >= 0 || (bits & (bits - 1)) != 0) return false;   // a second set bit
            found = (w << 6) + System.Numerics.BitOperations.TrailingZeroCount(bits);
        }
        tokenId = found;
        return found >= 0;
    }

    /// <summary>Gets the underlying bit storage as a span for vectorized masking.</summary>
    public readonly ReadOnlySpan<long> AsSpan() => _bits;
}
