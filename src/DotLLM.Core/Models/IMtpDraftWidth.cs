namespace DotLLM.Core.Models;

/// <summary>
/// A model whose MTP drafter builds its block for a draft width the caller can choose (a block drafter: DFlash). <c>TextGenerator</c> hands it an explicit K
/// before it caps K at <see cref="IModel.MtpMaxDraftTokens"/>, so a user's K above the model's default width still wins (#2430).
/// </summary>
public interface IMtpDraftWidth
{
    /// <summary>The caller explicitly asked for <paramref name="k"/> drafts per round.</summary>
    void SetMtpDraftWidth(int k);
}
