using System.Runtime.CompilerServices;

namespace DotLLM.Engine.Speculation;

/// <summary>
/// Online suffix automaton over a token-id history (issue #2290; Blumer et al. 1985, the textbook construction). After every
/// <see cref="Append(int)"/> it knows the longest suffix of the history that also occurred earlier, and where its latest earlier occurrence ended,
/// so a drafter can propose the tokens that followed that occurrence.
/// </summary>
/// <remarks>
/// <para>
/// Each state is a class of substrings with the same set of end positions. <c>_pos[v]</c> is the latest end position known for state <c>v</c>.
/// After appending token <c>i</c> the new state's suffix link <c>w</c> is the longest suffix with another occurrence: its match length is
/// <c>_len[w]</c> and its latest EARLIER occurrence ended at <c>_pos[w]</c>, read before the link path is refreshed to <c>i</c>. Refreshing the
/// whole link path would cost O(path) per token (O(n) on a periodic history), so at most <c>maxLinkRefresh</c> links are refreshed per
/// token. A state that was not refreshed keeps an older end position, which is still a real occurrence (end-position sets only grow, and a clone
/// inherits the original's), so a proposal is always a true match of the reported length; it is merely not always the newest. With
/// <c>maxLinkRefresh = int.MaxValue</c> it is exactly the newest.
/// </para>
/// <para>
/// Transitions live in one open-addressed table keyed by (state, token) because the alphabet is a 150k-token vocabulary, plus a per-state edge
/// list so that cloning a state can copy its edges. All buffers are token-id metadata (not tensor data); they grow by doubling and never shrink.
/// </para>
/// </remarks>
public sealed class TokenSuffixAutomaton
{
    /// <summary>Default links refreshed per appended token (bounded insert cost).</summary>
    public const int DefaultMaxLinkRefresh = 16;

    private readonly int _maxLinkRefresh;
    private readonly int _breakToken;

    private int[] _tokens;
    private int _count;

    // states
    private int[] _len = [], _link = [], _pos = [], _firstEdge = [];
    private int _states;
    private int _last;

    // edges: (source state, token, target, next edge of the same source state)
    private int[] _eSrc = [], _eTok = [], _eTarget = [], _eNext = [];
    private int _edges;

    // open-addressed table: (state, token) -> edge index + 1 (0 = empty); kept at <= 25% load
    private int[] _table = [];
    private int _tableMask;

    private int _matchLength;
    private int _matchEnd;   // index of the last token of the latest earlier occurrence of the longest recurring suffix; -1 when none

    /// <summary>Creates an empty automaton.</summary>
    /// <param name="maxLinkRefresh">Suffix links refreshed per token; <see cref="int.MaxValue"/> makes the match exactly the newest occurrence.</param>
    /// <param name="initialCapacity">Tokens to size for; grows on demand.</param>
    /// <param name="breakToken">A token whose id does not say what its row holds (an image placeholder, #2447), or -1. Each occurrence is stored as
    /// a negative value of its own, so it matches nothing, and a draft ends before it: the id is never proposed.</param>
    public TokenSuffixAutomaton(int maxLinkRefresh = DefaultMaxLinkRefresh, int initialCapacity = 1024, int breakToken = -1)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxLinkRefresh, 1);
        _breakToken = breakToken;
        _maxLinkRefresh = maxLinkRefresh;
        int cap = Math.Max(initialCapacity, 16);
        _tokens = new int[cap];
        ResizeStates(2 * cap + 2);
        ResizeEdges(3 * cap + 3);
        SetTable(8 * cap);
        Reset();
    }

    /// <summary>Tokens appended so far.</summary>
    public int Count => _count;

    /// <summary>Length of the longest suffix of the history that occurred earlier; 0 when none.</summary>
    public int MatchLength => _matchLength;

    /// <summary>Index of the last token of that suffix's latest earlier occurrence, or -1.</summary>
    public int MatchEnd => _matchEnd;

    /// <summary>The token history; a break token reads as a negative value.</summary>
    public ReadOnlySpan<int> Tokens => _tokens.AsSpan(0, _count);

    /// <summary>Drops the whole history.</summary>
    public void Reset()
    {
        _count = 0;
        _edges = 0;
        _states = 1;
        _len[0] = 0; _link[0] = -1; _pos[0] = -1; _firstEdge[0] = -1;
        _last = 0;
        _matchLength = 0;
        _matchEnd = -1;
        Array.Clear(_table);
    }

    /// <summary>Appends tokens in order.</summary>
    /// <param name="tokens">The tokens.</param>
    public void Append(ReadOnlySpan<int> tokens)
    {
        foreach (int t in tokens) Append(t);
    }

    /// <summary>
    /// Cuts the history back to its first <paramref name="newCount"/> tokens (a rolled-back round, or a prefix-cache resume): the automaton is
    /// rebuilt from the retained prefix, since a suffix automaton has no cheap pop.
    /// </summary>
    /// <param name="newCount">Tokens to keep; at most <see cref="Count"/>.</param>
    public void Truncate(int newCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(newCount);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(newCount, _count);
        if (newCount == _count) return;
        int[] keep = _tokens.AsSpan(0, newCount).ToArray();
        Reset();
        foreach (int t in keep) Append(t);
    }

    /// <summary>Adds the next history token.</summary>
    /// <param name="token">The token.</param>
    public void Append(int token)
    {
        int i = _count;
        if (token == _breakToken) token = ~i;
        if (i == _tokens.Length) Array.Resize(ref _tokens, _tokens.Length * 2);
        _tokens[i] = token;
        _count = i + 1;
        if (_states + 2 >= _len.Length) ResizeStates(_len.Length * 2);

        int cur = _states++;
        _len[cur] = _len[_last] + 1;
        _pos[cur] = i;
        _firstEdge[cur] = -1;
        int p = _last;
        while (p != -1 && FindEdge(p, token) < 0)
        {
            AddEdge(p, token, cur);
            p = _link[p];
        }
        if (p == -1)
        {
            _link[cur] = 0;
        }
        else
        {
            int q = _eTarget[FindEdge(p, token)];
            if (_len[p] + 1 == _len[q])
            {
                _link[cur] = q;
            }
            else
            {
                int clone = _states++;
                _len[clone] = _len[p] + 1;
                _link[clone] = _link[q];
                _pos[clone] = _pos[q];   // an end position of q is an end position of the clone (its end-position set is a superset)
                _firstEdge[clone] = -1;
                for (int e = _firstEdge[q]; e >= 0; e = _eNext[e])
                    AddEdge(clone, _eTok[e], _eTarget[e]);
                while (p != -1)
                {
                    int pe = FindEdge(p, token);
                    if (pe < 0 || _eTarget[pe] != q) break;
                    _eTarget[pe] = clone;
                    p = _link[p];
                }
                _link[q] = clone;
                _link[cur] = clone;
            }
        }
        _last = cur;

        // The longest suffix with an earlier occurrence is the new state's link; its position is read BEFORE the refresh below stamps it with i.
        int w = _link[cur];
        if (w <= 0)
        {
            _matchLength = 0;
            _matchEnd = -1;
        }
        else
        {
            _matchLength = _len[w];
            _matchEnd = _pos[w];
        }

        int refreshed = 0;
        for (int v = w; v > 0 && refreshed < _maxLinkRefresh; v = _link[v], refreshed++)
            _pos[v] = i;
    }

    /// <summary>
    /// Writes the continuation of the current best match into <paramref name="drafts"/>: the tokens after its latest earlier occurrence. When the
    /// match overlaps the end of the history (a periodic run) the continuation repeats the period, LZ77-style.
    /// </summary>
    /// <param name="drafts">Destination; its length caps the number of drafts.</param>
    /// <param name="minMatch">Shortest match length worth drafting from.</param>
    /// <param name="matchLength">The match length, 0 when nothing was drafted.</param>
    /// <returns>Drafts written.</returns>
    public int Draft(Span<int> drafts, int minMatch, out int matchLength)
    {
        matchLength = 0;
        if (drafts.IsEmpty || _matchLength < Math.Max(minMatch, 1) || _matchEnd < 0) return 0;
        matchLength = _matchLength;
        int last = _count - 1;
        int period = last - _matchEnd;
        for (int j = 0; j < drafts.Length; j++)
        {
            int src = _matchEnd + 1 + j;
            int token = src <= last ? _tokens[src] : drafts[j - period];
            if (token < 0)   // a break row
            {
                if (j == 0) matchLength = 0;
                return j;
            }
            drafts[j] = token;
        }
        return drafts.Length;
    }

    // ── internals ─────────────────────────────────────────────────────────────────────────────────────────────

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int Slot(int state, int token)
    {
        ulong h = (((ulong)(uint)state << 32) | (uint)token) * 0x9E3779B97F4A7C15UL;
        return (int)(h >> 32) & _tableMask;
    }

    private int FindEdge(int state, int token)
    {
        for (int s = Slot(state, token); ; s = (s + 1) & _tableMask)
        {
            int e = _table[s] - 1;
            if (e < 0) return -1;
            if (_eTok[e] == token && _eSrc[e] == state) return e;
        }
    }

    private void AddEdge(int state, int token, int target)
    {
        if (_edges == _eTok.Length) ResizeEdges(_eTok.Length * 2);
        if ((_edges + 1) * 4 > _table.Length) { SetTable(_table.Length * 2); for (int k = 0; k < _edges; k++) Insert(k); }
        int e = _edges++;
        _eSrc[e] = state;
        _eTok[e] = token;
        _eTarget[e] = target;
        _eNext[e] = _firstEdge[state];
        _firstEdge[state] = e;
        Insert(e);
    }

    private void Insert(int e)
    {
        int s = Slot(_eSrc[e], _eTok[e]);
        while (_table[s] != 0) s = (s + 1) & _tableMask;
        _table[s] = e + 1;
    }

    private void ResizeStates(int n)
    {
        Array.Resize(ref _len, n); Array.Resize(ref _link, n); Array.Resize(ref _pos, n); Array.Resize(ref _firstEdge, n);
    }

    private void ResizeEdges(int n)
    {
        Array.Resize(ref _eSrc, n); Array.Resize(ref _eTok, n); Array.Resize(ref _eTarget, n); Array.Resize(ref _eNext, n);
    }

    private void SetTable(int n)
    {
        int size = 16;
        while (size < n) size <<= 1;
        _table = new int[size];
        _tableMask = size - 1;
    }
}
