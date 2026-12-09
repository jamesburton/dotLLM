namespace DotLLM.Core.Constraints;

/// <summary>
/// A stateful constraint that restricts which tokens can be sampled at each decoding step.
/// Used for structured output: JSON schema, regex, grammar-guided generation.
/// </summary>
public interface IDecodingConstraint
{
    /// <summary>
    /// Updates internal state after a token has been sampled.
    /// </summary>
    /// <param name="tokenId">The token ID that was selected.</param>
    void Advance(int tokenId);

    /// <summary>
    /// Returns a bitmask of which tokens are allowed at the current state.
    /// </summary>
    /// <returns>Token mask with allowed tokens set.</returns>
    TokenMask GetAllowedTokens();

    /// <summary>
    /// Whether the constraint is fully satisfied (e.g., JSON object is closed).
    /// </summary>
    /// <returns>True if generation can stop with a valid output.</returns>
    bool IsComplete();

    /// <summary>
    /// Creates a snapshot of the current state for speculative decoding rollback.
    /// </summary>
    /// <returns>A deep copy of this constraint at its current state.</returns>
    IDecodingConstraint Clone();

    /// <summary>
    /// Resets the constraint to its initial state.
    /// </summary>
    void Reset();

    /// <summary>
    /// Writes the maximal run of tokens the constraint forces from its current state: states that allow exactly one token (issue #2290). Nothing is
    /// sampled for such a token, so a speculative round can propose the whole run as drafts without a model call. The run ends at the first state that
    /// allows two or more tokens (or none), when <paramref name="dst"/> is full, or after the token that completes the constraint. This constraint's
    /// own state is not changed.
    /// </summary>
    /// <remarks>
    /// The default implementation advances a <see cref="Clone"/> and reads each state's cached <see cref="GetAllowedTokens"/> mask, which the verify
    /// pass needs again anyway. A constraint with a cheaper way to know its forced continuation (a literal in a schema) may override it.
    /// </remarks>
    /// <param name="dst">Destination; its length caps the run.</param>
    /// <returns>Tokens written; 0 when the current state allows more than one token.</returns>
    int TryGetForcedTokens(Span<int> dst)
    {
        if (dst.IsEmpty || IsComplete()) return 0;
        IDecodingConstraint probe = Clone();
        int n = 0;
        while (n < dst.Length)
        {
            if (!probe.GetAllowedTokens().TryGetSingle(out int token)) break;
            dst[n++] = token;
            probe.Advance(token);
            if (probe.IsComplete()) break;
        }
        return n;
    }
}
