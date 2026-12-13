# #2239 round 2, L1 first experiment (CPU only): survivor counts of the exact two-stage LM head.
# usage: python -I l1_survivors.py <gguf shard with output.weight> <hid.f32> <top.i32> [hidden=2048]
#
# q8_0 weight q = c + e with c = 16*(q >> 4) + 7.5 (coarse plane: the high nibble, centred) and e = (q & 15) - 7.5 in [-7.5, 7.5].
# The activation is the LM head's Q8_1 row (x^ = d_x * q_x per 32-block). exact_r = sum_b d_w[r,b] (q_r,b . x^_b), coarse_r = sum_b d_w[r,b] (c_r,b . x^_b),
# |exact_r - coarse_r| <= R_r * ||x^||  with R_r = || d_w[r,b] * e_r,b ||_2  (Cauchy-Schwarz over the whole row).
# Survivors: tau = max_r (coarse_r - B_r) is a lower bound on max_r exact_r; any row with coarse_r + B_r < tau cannot be the arg-max.
import sys, numpy as np
sys.path.insert(0, r'C:\Development\llama.cpp-qwen4\gguf-py')
import gguf

gpath, hpath, tpath = sys.argv[1], sys.argv[2], sys.argv[3]
H = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
r = gguf.GGUFReader(gpath)
t = next(t for t in r.tensors if t.name == 'output.weight')
raw = np.asarray(t.data).reshape(-1)
V = raw.size // (H // 32 * 34)
blk = raw.view(np.uint8).reshape(V, H // 32, 34)
dw = blk[:, :, :2].copy().view(np.float16)[:, :, 0].astype(np.float32)          # [V, B]
q = blk[:, :, 2:].copy().view(np.int8).astype(np.int16)                          # [V, B, 32]
hi = (q >> 4)                                                                    # arithmetic: -8..7
lo = (q & 15)                                                                    # 0..15
assert np.all(16 * hi + lo == q)
W = (q.astype(np.float32) * dw[:, :, None]).reshape(V, H)
C = ((16 * hi.astype(np.float32) + 7.5) * dw[:, :, None]).reshape(V, H)
E = ((lo.astype(np.float32) - 7.5) * dw[:, :, None]).reshape(V, H)
R = np.sqrt((E.astype(np.float64) ** 2).sum(1)).astype(np.float32)               # [V], computed once at load (1 MiB)
# per-block Cauchy-Schwarz (tighter: sum_b ||e_r,b * d|| * ||x^_b|| <= R_r ||x^||): A[r,b] = d_w[r,b] * ||e_r,b||, 64 values per row
A = np.sqrt((E.reshape(V, H // 32, 32).astype(np.float64) ** 2).sum(2)).astype(np.float32)   # [V, B]
del q, hi, lo, E

X = np.fromfile(hpath, dtype=np.float32).reshape(-1, H)
top = np.fromfile(tpath, dtype=np.int32)
N = X.shape[0]
# Q8_1 as quantize_q8_1: d = amax/127, q = round(x/d)
xb = X.reshape(N, H // 32, 32)
dx = np.abs(xb).max(2) / 127.0
qx = np.where(dx[:, :, None] > 0, np.rint(xb / np.where(dx[:, :, None] > 0, dx[:, :, None], 1)), 0)
Xh = (qx * dx[:, :, None]).reshape(N, H).astype(np.float32)
xn = np.linalg.norm(Xh.astype(np.float64), axis=1).astype(np.float32)
XB = np.linalg.norm(Xh.reshape(N, H // 32, 32).astype(np.float64), axis=2).astype(np.float32)   # [N, B]

rng = np.random.default_rng(7)
Rshuf = R[rng.permutation(V)]
res = {'per-block': [], 'per-block A/4 (loosened)': [], 'real': [], 'zero': [], 'shuffled R (wrong plane)': [], 'R/2 (loosened mutant)': []}
mism = {k: 0 for k in res}
gpu_agree = 0; gaps = []
CH = 64
for s in range(0, N, CH):
    xs = Xh[s:s + CH]
    ex = xs @ W.T                                    # [n, V] exact
    co = xs @ C.T                                    # [n, V] coarse
    pb = XB[s:s + CH] @ A.T                          # [n, V] per-block bound
    for j in range(xs.shape[0]):
        e, c, nrm = ex[j], co[j], xn[s + j]
        am = int(np.argmax(e)); gpu_agree += am == top[s + j]
        srt = np.partition(e, -2)[-2:]; gaps.append(float(srt[1] - srt[0]))
        for name, BB in (('per-block', pb[j]), ('per-block A/4 (loosened)', pb[j] * 0.25)):
            B = BB * (1 + 1e-5) + 1e-4
            tau = np.max(c - B); surv = np.nonzero(c + B >= tau)[0]
            res[name].append(surv.size); best = surv[np.argmax(e[surv])]; mism[name] += int(e[best] != e[am])
        for name, RR in (('real', R), ('zero', np.zeros_like(R)), ('shuffled R (wrong plane)', Rshuf), ('R/2 (loosened mutant)', R * 0.5)):
            B = RR * nrm * (1 + 1e-5) + 1e-4             # float headroom
            tau = np.max(c - B)
            surv = np.nonzero(c + B >= tau)[0]
            res[name].append(surv.size)
            best = surv[np.argmax(e[surv])]
            mism[name] += int(e[best] != e[am])
print(f'{N} rows; exact-arg-max == GPU arg-max on {gpu_agree}/{N}; top1-top2 exact gap median {np.median(gaps):.3f}')
print(f'bound B = R*||x^||: median {np.median(R) * np.median(xn):.2f} logits (R median {np.median(R):.4f}, ||x^|| median {np.median(xn):.2f})')
for name, v in res.items():
    v = np.array(v)
    cost = 1.29 + 0.10 + np.minimum(v, 248320) * 2.43 / 248320   # coarse plane + bound/select + in-place rescore of every survivor (ms at the roofline)
    print(f'  {name:26s} survivors mean {v.mean():8.0f}, est. head ms (rescore all survivors) {cost.mean():.2f} vs 2.43 |  median {int(np.median(v)):7d}  p90 {int(np.percentile(v, 90)):7d}  max {v.max():7d}  >30K {100 * (v > 30000).mean():5.1f}%  arg-max mismatches {mism[name]}')
