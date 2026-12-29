"""Fermion runtime black-box oracle -> llama.cpp --kl-divergence-base file (#2498).
Feeds fixed token ids one at a time (step_token) with the most exact settings (kv fp16, no block-skip, no spec, no turbo)
and writes per-position log-probs. Runtime outputs are used ONLY to validate/refine dotLLM's Neutrino-2 decoder."""
import sys, json, struct, time, hashlib
import numpy as np
from huggingface_hub import try_to_load_from_cache
from fermion._neutrino2._gpu.backend import GpuNativeEngine

tok_json, out_path, mode = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "full")
cfg = json.load(open(tok_json))
nctx, nvocab, nchunk, toks = cfg["n_ctx"], cfg["n_vocab"], cfg["n_chunk"], cfg["tokens"]
import os
# N2_MODEL_PATH: a local, data-only-edited copy for the matched ablation (n2_ablate.py); default = the HF cache file.
model = os.environ.get("N2_MODEL_PATH") or try_to_load_from_cache("FermionResearch/Neutrino-2", "neutrino-2-server.weights",
                               revision="8b242b071c7ff77d34a57c42deb4450d36ce7c27")
print("model", model, flush=True)
eng = GpuNativeEngine(model, max_seq=max(512, nctx + 8), spec_path=None, kv_mode="fp16", kv_blk_skip=False, quiet=True)
print("kv", eng.kv_label() if hasattr(eng, "kv_label") else "?", flush=True)
for name, val in (("set_spec_enabled", False), ("set_kv_blk_skip", False)):
    if hasattr(eng, name):
        try: print(name, getattr(eng, name)(val), flush=True)
        except Exception as e: print(name, "err", e, flush=True)
if hasattr(eng, "set_turbo_mode"):
    try: print("turbo off", eng.set_turbo_mode(False), flush=True)
    except Exception as e: print("turbo err", e, flush=True)

first = nctx // 2
nscored = nctx - 1 - first
nv = 2 * ((nvocab + 1) // 2) + 4

def run_chunk(c):
    eng.reset_cache()
    ids = toks[c * nctx:(c + 1) * nctx]
    rows = []
    for i, t in enumerate(ids[:-1]):
        tok, lg = eng.step_token(int(t), need_logits=(i >= first))
        if i >= first:
            l = np.array(lg, dtype=np.float64)
            rows.append((tok, l))
    return rows

if mode == "sanity":
    a = run_chunk(0); b = run_chunk(0)
    l0 = a[0][1]
    print("vocab", l0.size, "finite", np.isfinite(l0).mean(), "unique", np.unique(np.round(l0, 3)).size,
          "argmax==tok", np.mean([int(np.argmax(r[1])) == r[0] for r in a]),
          "repeat max|d|", max(float(np.max(np.abs(x[1] - y[1]))) for x, y in zip(a, b)), flush=True)
    sys.exit(0)

t0 = time.time()
with open(out_path, "wb") as f:
    f.write(b"_logits_"); f.write(struct.pack("<3i", nctx, nvocab, nchunk))
    f.write(struct.pack("<%di" % len(toks), *toks))
    for c in range(nchunk):
        for tok, l in run_chunk(c):
            full = np.full(nvocab, -np.inf); full[:min(nvocab, l.size)] = l[:nvocab]
            m = full.max(); lp = full - (m + np.log(np.exp(full - m).sum()))
            mn = max(lp[np.isfinite(lp)].min(), -16.0) if np.isfinite(lp).any() else -16.0
            mx = lp.max(); sc = (mx - mn) / 65535.0
            u = np.clip(np.round((np.where(np.isfinite(lp), lp, mn) - mn) / sc), 0, 65535).astype("<u2")
            buf = np.zeros(nv, "<u2"); buf[4:4 + nvocab] = u
            row = bytearray(buf.tobytes()); row[0:8] = struct.pack("<2f", sc, mn)
            f.write(row)
        print("chunk", c, "done", round(time.time() - t0, 1), "s", flush=True)
print("sha256", hashlib.sha256(open(out_path, "rb").read()).hexdigest())
