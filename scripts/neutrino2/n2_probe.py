"""Trellis-hash probe runner (#2498, allowed by James 2026-12-26). Runs a data-only-edited LOCAL copy of the Neutrino-2 server
weights (see n2_ablate.py `probe=`) in Fermion's runtime as a black box and saves, for every input position, the raw logits of a
fixed list of head tokens (f16). Runtime outputs are used ONLY to recover the trellis state->codeword map for this model.

  python n2_probe.py <probe-tokens.json> <out.npy>     (N2_MODEL_PATH = the edited copy)
  probe-tokens.json: {"n_ctx": C, "tokens": [...], "head_tokens": [...]}; the cache is reset every C tokens."""
import sys, json, os, time, hashlib
import numpy as np
from fermion._neutrino2._gpu.backend import GpuNativeEngine

cfg = json.load(open(sys.argv[1])); out = sys.argv[2]
nctx, toks, ht = cfg["n_ctx"], cfg["tokens"], np.array(cfg["head_tokens"], np.int64)
model = os.environ["N2_MODEL_PATH"]
print("model", model, flush=True)
eng = GpuNativeEngine(model, max_seq=nctx + 8, spec_path=None, kv_mode="fp16", kv_blk_skip=False, quiet=True)
for name in ("set_spec_enabled", "set_kv_blk_skip", "set_turbo_mode"):
    if hasattr(eng, name):
        try: getattr(eng, name)(False)
        except Exception as e: print(name, "err", e, flush=True)
res = np.zeros((len(toks), ht.size), np.float16)
amax = 0.0; t0 = time.time()
for i, t in enumerate(toks):
    if i % nctx == 0: eng.reset_cache()
    _, lg = eng.step_token(int(t), need_logits=True)
    l = np.asarray(lg, dtype=np.float32)
    amax = max(amax, float(np.abs(l).max()))
    res[i] = l[ht]
    if (i + 1) % 1024 == 0: print(i + 1, round(time.time() - t0, 1), "s", flush=True)
np.save(out, res)
print("done", len(toks), "max|logit|", amax, "vocab", l.size, "sha256", hashlib.sha256(open(out, "rb").read()).hexdigest(), flush=True)
