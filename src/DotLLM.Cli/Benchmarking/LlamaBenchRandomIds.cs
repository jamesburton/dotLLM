namespace DotLLM.Cli.Benchmarking;

/// <summary>
/// Reproduces the prompt ids <c>llama-bench</c> feeds for a prefill test (#2348), so prefill can be compared like for like.
/// </summary>
/// <remarks>
/// <para>
/// <c>test_prompt</c> in <c>tools/llama-bench/llama-bench.cpp</c> fills each prompt with <c>std::rand() % n_vocab</c>, except the
/// first token of the call, which is BOS when <c>llama_vocab_get_add_bos</c> is set (that case draws nothing). Nothing in llama-bench
/// calls <c>srand</c>, so the C runtime's default seed of 1 applies, and the single stream runs on through the warm-up prompt and then
/// each repetition (one call each). On the Windows C runtime (MSVC and UCRT, which MinGW also links) <c>rand()</c> is the linear
/// congruential generator <c>state = state * 214013 + 2531011</c>, returning <c>(state &gt;&gt; 16) &amp; 0x7fff</c>; verified against a
/// compiled C program. A <c>llama-bench</c> built against glibc uses a different generator and gives different ids, so this matches
/// Windows builds only. Because <c>rand()</c> is at most 32767, a vocabulary above 32768 entries only ever yields ids below 32768.
/// </para>
/// </remarks>
public sealed class LlamaBenchRandomIds
{
    private uint _state = 1;
    private readonly int _vocabSize;
    private readonly int _bosTokenId;

    /// <param name="vocabSize"><c>llama_vocab_n_tokens</c>: the number of entries in the vocabulary.</param>
    /// <param name="bosTokenId">BOS id to place first, or -1 when the vocabulary does not add one.</param>
    public LlamaBenchRandomIds(int vocabSize, int bosTokenId)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        _vocabSize = vocabSize;
        _bosTokenId = bosTokenId;
    }

    /// <summary>The next value of the Windows C runtime <c>rand()</c> (0..32767).</summary>
    public int Rand()
    {
        _state = unchecked(_state * 214013u + 2531011u);
        return (int)((_state >> 16) & 0x7fff);
    }

    /// <summary>One <c>test_prompt</c> call's ids: BOS first when set (no draw), every other position <c>rand() % vocabSize</c>.</summary>
    public int[] NextPrompt(int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        var prompt = new int[length];
        int i = 0;
        if (_bosTokenId >= 0) prompt[i++] = _bosTokenId;
        for (; i < length; i++) prompt[i] = Rand() % _vocabSize;
        return prompt;
    }
}
