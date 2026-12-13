# #2239 M1 offline shortlist audit. Usage: python draft_audit.py <trace dir> <wiki.i32> <vocab>
# For each candidate static list L and each workload: outside-rate = drafts whose full-head token is NOT in (L ∪ context ∪ special),
# and lost-accepts = accepted drafts that were outside (the acceptance a shortlist would give up, to first order).
import sys, os, glob, numpy as np
d, wiki, V = sys.argv[1], sys.argv[2], int(sys.argv[3])
w = np.fromfile(wiki, dtype=np.int32)
u, c = np.unique(w, return_counts=True)
wiki_order = u[np.argsort(-c, kind='stable')]
special = set(np.fromfile(os.path.join(d, 'special.i32'), dtype=np.int32).tolist())
rng = np.random.default_rng(1234)

def wiki_fill(n):  # wiki frequency order, then BPE rank (low ids) fill
    s = list(wiki_order[:n]); seen = set(s); i = 0
    while len(s) < n:
        if i not in seen: s.append(i); seen.add(i)
        i += 1
    return set(s)

lists = {
    'wiki16k': set(wiki_order[:16384].tolist()),
    'low16k': set(range(16384)),
    'wiki16k+low': wiki_fill(16384),
    'wiki8k+low16k': set(wiki_order[:8192].tolist()) | set(range(16384 - 0)),
    'low32k': set(range(32768)),
    'wiki19k+low32k': wiki_fill(32768),
    'random16k (control)': set(rng.choice(V, 16384, replace=False).tolist()),
    'none (ctx only)': set(),
}
print('list sizes:', {k: len(v) for k, v in lists.items()}, 'special', len(special))
labels = sorted(os.path.basename(p)[:-10] for p in glob.glob(os.path.join(d, '*.draft.tsv')))
tot = {k: [0, 0, 0, 0, 0] for k in lists}   # steps, outside, accepted, lost accepted, max dyn size
for lab in labels:
    seq = np.fromfile(os.path.join(d, lab + '.seq.i32'), dtype=np.int32)
    rows = np.loadtxt(os.path.join(d, lab + '.draft.tsv'), dtype=np.int64, ndmin=2)
    line = f'{lab:10s} steps {len(rows):4d} acc {rows[:,3].mean()*100:5.1f}% |'
    for name, L in lists.items():
        out = lost = 0; dyn = 0
        ctx = set(); cl = 0; prev_round = None
        appended = set()
        for commit, step, tokid, acc in rows:
            if commit > cl: ctx.update(seq[cl:commit].tolist()); cl = commit
            inl = tokid in L or tokid in ctx or tokid in special
            dyn = max(dyn, len(L | ctx | special)) if name.startswith('wiki16k+') else dyn
            if not inl:
                out += 1; lost += acc
        n = len(rows); a = rows[:, 3].sum()
        t = tot[name]; t[0] += n; t[1] += out; t[2] += a; t[3] += lost; t[4] = max(t[4], dyn)
        line += f' {name.split()[0]} {100*out/n:4.1f}%/{100*lost/max(a,1):4.1f}%'
    print(line)
print('\nTOTAL: list: outside-rate of drafts / share of accepted drafts lost')
for name, t in tot.items():
    print(f'  {name:22s} outside {100*t[1]/t[0]:5.2f}%   lost accepts {100*t[3]/max(t[2],1):5.2f}%   (steps {t[0]}, accepted {t[2]})' + (f'  max dyn list {t[4]}' if t[4] else ''))
