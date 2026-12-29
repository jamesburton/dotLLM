"""Fermion runtime greedy oracle (#2498): same prompts/lengths as the Inkling 2 greedy file; records gen_ids and top1-top2 margins."""
import sys, json
import numpy as np
from huggingface_hub import try_to_load_from_cache
from fermion._neutrino2._gpu.backend import GpuNativeEngine
src, out = sys.argv[1], sys.argv[2]
P = json.load(open(src, encoding="utf-8"))
model = try_to_load_from_cache("FermionResearch/Neutrino-2", "neutrino-2-server.weights", revision="8b242b071c7ff77d34a57c42deb4450d36ce7c27")
eng = GpuNativeEngine(model, max_seq=1024, spec_path=None, kv_mode="fp16", kv_blk_skip=False, quiet=True)
eng.set_spec_enabled(False); eng.set_kv_blk_skip(False)
res = {}
for name, p in P.items():
    eng.reset_cache()
    lg = None
    for t in p["prompt_ids"]:
        _, lg = eng.step_token(int(t), need_logits=True)
    gen, mg = [], []
    for j in range(len(p["gen_ids"])):
        l = np.array(lg, dtype=np.float64); o = np.argsort(-l)[:2]
        gen.append(int(o[0])); mg.append(float(l[o[0]] - l[o[1]]))
        if j + 1 < len(p["gen_ids"]):
            _, lg = eng.step_token(int(o[0]), need_logits=True)
    res[name] = {"text": p.get("text", ""), "prompt_ids": p["prompt_ids"], "gen_ids": gen, "margins": mg}
    same = 0
    while same < len(gen) and gen[same] == p["gen_ids"][same]: same += 1
    print(name, "steps", len(gen), "identical-prefix vs NVFP4 llama.cpp", same, flush=True)
json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
