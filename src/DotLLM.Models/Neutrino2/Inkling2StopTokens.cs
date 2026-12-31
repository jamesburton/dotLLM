namespace DotLLM.Models.Neutrino2;

/// <summary>
/// End-of-generation ids for the Inkling 2 family (Inkling-2-Mini GGUF and Neutrino-2, #2511). The release declares only
/// <c>&lt;|content_model_end_sampling|&gt;</c> (200006) as EOS, but a plain answer ends with <c>&lt;|end_message|&gt;</c> (200010) and the model then
/// keeps writing its next header. The message terminator is the release's own special token (it closes every message in the shipped chat
/// template), so it is added to the stop set whenever the vocabulary carries it; this is the documented per-architecture default for releases whose
/// <c>generation_config.json</c> lists only the sampling terminator.
/// </summary>
public static class Inkling2StopTokens
{
    /// <summary>Text of the message terminator.</summary>
    public const string EndMessage = "<|end_message|>";

    /// <summary>
    /// The extra stop ids: every id in <paramref name="declaredEos"/> (a <c>generation_config</c> / <c>config</c> <c>eos_token_id</c> list) plus the
    /// id of <see cref="EndMessage"/> when <paramref name="idOf"/> finds it. The primary EOS is excluded by the caller's own handling.
    /// </summary>
    /// <param name="declaredEos">EOS ids the release's files declare.</param>
    /// <param name="idOf">Looks a token text up in the vocabulary (-1 when absent).</param>
    /// <returns>Distinct non-negative ids.</returns>
    public static int[] Derive(IEnumerable<int> declaredEos, Func<string, int> idOf)
    {
        var ids = new List<int>();
        foreach (int id in declaredEos) if (id >= 0 && !ids.Contains(id)) ids.Add(id);
        int em = idOf(EndMessage);
        if (em >= 0 && !ids.Contains(em)) ids.Add(em);
        return ids.ToArray();
    }
}
