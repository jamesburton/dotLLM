using DotLLM.Core.Sampling;

namespace DotLLM.Engine.Samplers.StopConditions;

/// <summary>
/// End-of-generation ids with one gated member (#2526): <c>stopId</c> (Inkling 2's <c>&lt;|end_message|&gt;</c>) closes a thinking message when it
/// follows <c>openId</c> (<c>&lt;|content_thinking|&gt;</c>) and ends the turn otherwise. Every other id in the set stops as in
/// <see cref="EosStopCondition"/>. Stateful: one instance per generated sequence.
/// </summary>
public sealed class GatedTokenStopCondition : IStopCondition
{
    private readonly int[] _eogIds;
    private readonly int _stopId;
    private readonly int _openId;
    private bool _inside;

    /// <summary>Creates the condition.</summary>
    /// <param name="eogIds">The full end-of-generation set (may contain <paramref name="stopId"/>); the first is the declared EOS.</param>
    /// <param name="stopId">The gated stop token.</param>
    /// <param name="openId">The token that opens the message in which <paramref name="stopId"/> does not stop.</param>
    public GatedTokenStopCondition(int[] eogIds, int stopId, int openId)
    {
        _eogIds = eogIds;
        _stopId = stopId;
        _openId = openId;
    }

    /// <inheritdoc/>
    public StopResult ShouldStop(int tokenId, IReadOnlyList<int> generatedTokens, string decodedText)
    {
        if (tokenId == _openId)
        {
            _inside = true;
            return StopResult.Continue;
        }
        if (tokenId == _stopId)
        {
            if (_inside)
            {
                _inside = false;
                return StopResult.Continue;
            }
            return StopResult.Stop;
        }
        return Array.IndexOf(_eogIds, tokenId) >= 0 ? StopResult.Stop : StopResult.Continue;
    }
}
