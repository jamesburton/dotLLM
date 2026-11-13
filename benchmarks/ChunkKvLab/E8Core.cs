using DotLLM.ChunkReuse;

namespace ChunkKvLab;

/// <summary>One E8 instance: the same chat history under an OLD and a NEW prefix (system prompt + tool block).</summary>
/// <param name="Id">Instance id.</param>
/// <param name="OldPrefix">Token ids of the prefix the stored rows were computed under.</param>
/// <param name="NewPrefix">Token ids of the edited prefix the request arrives with (may equal <paramref name="OldPrefix"/>: the control).</param>
/// <param name="Chunks">The reused history, one entry per message chunk (token ids, identical under both prefixes).</param>
/// <param name="Query">Fresh tokens after the history (last user/tool message + generation prompt); at least one.</param>
/// <param name="Continuation">The recorded next assistant turn.</param>
/// <param name="MaskCount">Leading continuation tokens that form the tool call (exact-match / mask NLL).</param>
internal sealed record E8Case(string Id, int[] OldPrefix, int[] NewPrefix, int[][] Chunks, int[] Query, int[] Continuation, int MaskCount);

/// <summary>One scored arm of one instance.</summary>
internal sealed record E8Arm(string Arm, int Pct, int Budget, int Selected, int ForwardCalls, double RecomputeMs, E4Command.Eval Eval);

internal static class E8Core
{
    /// <summary>NEW prefix followed by the history chunks.</summary>
    public static int[] NewContext(E8Case c) => throw new NotImplementedException();

    /// <summary>
    /// Prefills OLD prefix + chunks once and returns each chunk's rows in position-independent form (keys de-rotated by minus the
    /// chunk's old start). <paramref name="shiftError"/> deliberately mis-rotates (harness control).
    /// </summary>
    public static ChunkKvEntry[] StoreFromOldContext(LabModel lab, E8Case c, int shiftError = 0) => throw new NotImplementedException();

    /// <summary>Scores every arm at every budget against a full prefill of the NEW context.</summary>
    public static IReadOnlyList<E8Arm> Run(LabModel lab, E8Case c, IReadOnlyList<string> arms, IReadOnlyList<int> budgetsPct, int seed, int shiftError = 0)
        => throw new NotImplementedException();
}
