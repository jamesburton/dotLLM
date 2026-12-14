# #2239 round 2, M2 offline fit: confidence-gated draft length on a K=2 MTP trace (draudit with draudconf 1).
# usage: python m2_fit.py <trace dir> <draft_ms> <fwd1_ms> <fwd2_ms> <fwd3_ms> [round_overhead_ms=0]
# Policy (theta0, theta1): after draft 0, if p0 < theta0 -> K=0 round (draft 0 wasted, plain 1-row verify, 1 token);
# else if p0 < theta1 -> K=1 round (verify 2 rows, 1 + acc0 tokens); else K=2 (draft 1, verify 3 rows, 1 + acc0 + acc1 tokens).
# theta = (0, 0) reproduces the trace's K=2 rounds exactly. Control: the same fit with p0 shuffled across rounds.
import sys, os, glob, numpy as np
d = sys.argv[1]; D, F1, F2, F3 = map(float, sys.argv[2:6]); OV = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
CONF = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0   # ms per round to obtain p0 (charged to gated policies only, not to theta=(0,0))
SINGLE = len(sys.argv) > 8 and sys.argv[8] == 'single'   # theta0 fixed at 0: choose K=1 vs K=2 only
rounds = []   # (label, p0, m0, acc0, acc1)
for p in sorted(glob.glob(os.path.join(d, '*.draft.tsv'))):
    lab = os.path.basename(p)[:-10]
    rows = np.loadtxt(p, ndmin=2)
    i = 0
    while i < len(rows):
        c = rows[i][0]; g = []
        while i < len(rows) and rows[i][0] == c: g.append(rows[i]); i += 1
        if len(g) != 2: continue   # tail round
        rounds.append((lab, g[0][4], g[0][5], int(g[0][3]), int(g[1][3])))
labs = np.array([r[0] for r in rounds]); P0 = np.array([r[1] for r in rounds]); A0 = np.array([r[3] for r in rounds]); A1 = np.array([r[4] for r in rounds])
print(f'{len(rounds)} K=2 rounds from {len(set(labs))} workloads; acc0 {A0.mean():.3f}, acc1|acc0 {A1[A0 == 1].mean():.3f}')

def rate(p0, a0, a1, t0, t1):
    k0 = p0 < t0; k1 = (~k0) & (p0 < t1); k2 = ~(k0 | k1)
    tok = k0.sum() * 1 + (1 + a0[k1]).sum() + (1 + a0[k2] + a1[k2]).sum()
    ms = k0.sum() * (D + F1 + OV) + k1.sum() * (D + F2 + OV) + k2.sum() * (2 * D + F3 + OV)
    if t0 > 0 or t1 > 0: ms += len(p0) * CONF
    return tok / ms

grid0 = [0.0] if SINGLE else [0.0] + list(np.linspace(0.02, 0.6, 30)); grid1 = [0.0] + list(np.linspace(0.05, 0.98, 40))
def fit(p0, a0, a1):
    best = (rate(p0, a0, a1, 0, 0), 0.0, 0.0)
    for t0 in grid0:
        for t1 in grid1:
            if t1 < t0: continue
            r = rate(p0, a0, a1, t0, t1)
            if r > best[0]: best = (r, t0, t1)
    return best
base = rate(P0, A0, A1, 0, 0)
b, t0, t1 = fit(P0, A0, A1)
print(f'baseline K=2: {1000 * base:.2f} tok/s-equivalent | in-sample best theta0 {t0:.2f} theta1 {t1:.2f}: x{b / base:.3f}')
# leave-one-workload-out: fit on the others, apply to the held-out workload
tok_g = ms_g = 0; gains = []
for lab in sorted(set(labs)):
    tr = labs != lab; te = ~tr
    _, a, bb = fit(P0[tr], A0[tr], A1[tr])
    g = rate(P0[te], A0[te], A1[te], a, bb) / rate(P0[te], A0[te], A1[te], 0, 0)
    gains.append(g); print(f'  held-out {lab:8s}: theta ({a:.2f}, {bb:.2f}) -> x{g:.3f}')
print(f'leave-one-out: mean x{np.mean(gains):.3f} (min {min(gains):.3f}, max {max(gains):.3f})')
rng = np.random.default_rng(3); sh = []
for _ in range(20):
    ps = rng.permutation(P0); sb, _, _ = fit(ps, A0, A1); sh.append(sb / base)
print(f'shuffled-confidence control (in-sample fit, 20 shuffles): x{np.mean(sh):.3f} (max {max(sh):.3f})')
# oracle bound: K chosen per round with hindsight
orc_tok = orc_ms = 0
for a0, a1 in zip(A0, A1):
    opts = [(1, D + F1), (1 + a0, D + F2), (1 + a0 + a1, 2 * D + F3)]
    orc_tok_r, orc_ms_r = max(opts, key=lambda o: o[0] / o[1])
    orc_tok += orc_tok_r; orc_ms += orc_ms_r
print(f'hindsight oracle bound: x{(orc_tok / orc_ms) / base:.3f}')
