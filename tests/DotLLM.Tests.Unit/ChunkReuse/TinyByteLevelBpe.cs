using DotLLM.Tokenizers;
using DotLLM.Tokenizers.Bpe;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// A small, checked-in byte-level BPE (the real <see cref="BpeTokenizer"/> with the Qwen2 pre-tokenizer, no GGUF): the 256 GPT-2
/// byte tokens plus the merges that matter at a chunk edge. Newline runs (<c>"\n\n"</c>, <c>"\n\n\n"</c>, <c>"\r\n"</c>,
/// <c>"\r\n\r\n"</c>), indentation runs (<c>"  "</c>, <c>"    "</c>), leading-space pieces (<c>" int"</c>, <c>" public"</c>,
/// <c>" return"</c>) and a little punctuation, so the tokenizer merges across the places a chunker cuts the way a production
/// vocabulary does. In the GPT-2 byte spelling a space is <c>Ġ</c>, <c>\n</c> is <c>Ċ</c> and <c>\r</c> is <c>č</c>.
/// </summary>
internal static class TinyByteLevelBpe
{
    private static readonly string[] Extra =
    [
        // newline runs (LF and CRLF)
        "ĊĊ", "ĊĊĊ", "čĊ", "čĊčĊ",
        // indentation runs
        "ĠĠ", "ĠĠĠĠ", "ĠĠĠĠĠĠĠĠ",
        // leading-space words
        "Ġi", "Ġin", "Ġint", "Ġp", "Ġpu", "Ġpub", "Ġpubl", "Ġpubli", "Ġpublic",
        "Ġr", "Ġre", "Ġret", "Ġretu", "Ġretur", "Ġreturn",
        // words without a leading space
        "in", "int", "re", "ret", "retu", "retur", "return",
        // punctuation runs
        "()", ");", "=>", "{}", "};",
    ];

    private static readonly string[] Merges =
    [
        "Ċ Ċ", "ĊĊ Ċ", "č Ċ", "čĊ čĊ",
        "Ġ Ġ", "ĠĠ ĠĠ", "ĠĠĠĠ ĠĠĠĠ",
        "Ġ i", "Ġi n", "Ġin t",
        "Ġ p", "Ġp u", "Ġpu b", "Ġpub l", "Ġpubl i", "Ġpubli c",
        "Ġ r", "Ġr e", "Ġre t", "Ġret u", "Ġretu r", "Ġretur n",
        "i n", "in t", "r e", "re t", "ret u", "retu r", "retur n",
        "( )", ") ;", "= >", "{ }", "} ;",
    ];

    /// <summary>Builds the tokenizer. Every call yields an identical, stateless instance.</summary>
    public static ITokenizer Create()
    {
        string[] tokens = new string[256 + Extra.Length];
        char[] byteToUnicode = ByteToUnicode();
        for (int i = 0; i < 256; i++) tokens[i] = byteToUnicode[i].ToString();
        Array.Copy(Extra, 0, tokens, 256, Extra.Length);
        return BpeTokenizer.CreateTiktoken(tokens, Merges, tokenTypes: null, bosId: -1, eosId: -1, preTokenizerType: "qwen2");
    }

    /// <summary>GPT-2 <c>bytes_to_unicode</c>: printable bytes map to themselves, the rest to U+0100 and up in byte order.</summary>
    private static char[] ByteToUnicode()
    {
        char[] map = new char[256];
        for (int b = 33; b <= 126; b++) map[b] = (char)b;
        for (int b = 161; b <= 172; b++) map[b] = (char)b;
        for (int b = 174; b <= 255; b++) map[b] = (char)b;
        int n = 0;
        for (int b = 0; b < 256; b++)
            if (map[b] == 0) map[b] = (char)(0x100 + n++);
        return map;
    }
}
