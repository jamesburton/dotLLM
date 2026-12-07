namespace DotLLM.Core.Models;

/// <summary>
/// Implemented by a model that has no MTP draft-head path on its backend (yet) and says why, so the CLI and the server can refuse an
/// <c>--mtp-head</c> (or an <c>mtp-*.gguf</c> sibling they would auto-attach) by name instead of silently decoding without it. Distinct from
/// <see cref="IMtpHeadAttachable"/>: a model that cannot attach does not claim to.
/// </summary>
public interface IMtpHeadUnavailable
{
    /// <summary>Why this model cannot take an MTP head right now (names the tracking issue), or null when the question does not arise for this instance.</summary>
    string? MtpHeadUnavailableReason { get; }
}
