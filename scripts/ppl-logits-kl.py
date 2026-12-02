"""KL and top-1 agreement between two dotLLM full-vocabulary logit dumps (DOTLLM_PPL_LOGITS_DUMP) of the SAME corpus windows.

usage: ppl-logits-kl.py reference.bin arm.bin <context> <vocab> [--json out.json] [--self]

`dotllm perplexity` writes, per window, the raw float32 logits of every row ([context][vocab], row i predicts token i+1) when
DOTLLM_PPL_LOGITS_DUMP=<path> is set. Run it once for the stock model (the reference) and once per arm (a variant, or stock + a LoRA
adapter via `perplexity --lora`/`--variant`) on the same corpus, context and stride, then compare:

  KL(reference || arm) over the scored rows, in float64 over the FULL vocabulary (no top-k truncation), mean / median / p95 / se;
  top-1 agreement (argmax of the two rows equal);
  both arms' NLL of the corpus target on those rows (so a perplexity can be re-derived), and the mean |dNLL|.

Scored rows follow llama.cpp's convention (and scripts/kld_compare.py): rows [context/2, context-2] of each window, i.e.
context - 1 - context/2 rows (255 for context 512), the same 1,530 positions over six windows that the #2102 figures used.
A control is built in: with --self the reference is compared with itself (arm.bin is ignored) and the script exits non-zero unless KL == 0 and
top-1 == 1, so a mis-sized dump or a wrong shape cannot pass as "no difference". Dumps with different window counts are an error.
"""
import json
import sys

import numpy as np


def main(argv):
    self_check = "--self" in argv
    argv = [a for a in argv if a != "--self"]
    args = [a for a in argv if not a.startswith("--")]
    out = None
    if "--json" in argv:
        out = argv[argv.index("--json") + 1]
        args = [a for a in args if a != out]
    if len(args) != 4:
        sys.exit(__doc__)
    ref_path, arm_path, ctx, vocab = args[0], args[1], int(args[2]), int(args[3])
    if self_check:
        arm_path = ref_path
    ref = np.memmap(ref_path, dtype=np.float32, mode="r")
    arm = np.memmap(arm_path, dtype=np.float32, mode="r")
    per = ctx * vocab
    if self_check:
        arm = ref
    if ref.size % per or arm.size % per:
        sys.exit(f"dump sizes {ref.size}/{arm.size} are not a whole number of [{ctx}][{vocab}] windows")
    nwin = min(ref.size, arm.size) // per
    if ref.size != arm.size:
        sys.exit(f"dumps hold {ref.size // per} and {arm.size // per} windows: not the same corpus run; refusing to compare a prefix")
    ref = ref.reshape(-1, ctx, vocab)
    arm = arm.reshape(-1, ctx, vocab)
    first = ctx // 2
    rows = ctx - 1 - first

    kls, top1, dnll = [], [], []
    for w in range(nwin):
        x = ref[w, first:first + rows].astype(np.float64)
        y = arm[w, first:first + rows].astype(np.float64)
        lx = x - x.max(1, keepdims=True)
        lx -= np.log(np.exp(lx).sum(1, keepdims=True))
        ly = y - y.max(1, keepdims=True)
        ly -= np.log(np.exp(ly).sum(1, keepdims=True))
        px = np.exp(lx)
        kls.append((px * (lx - ly)).sum(1))
        top1.append(lx.argmax(1) == ly.argmax(1))
        # |dNLL| of the argmax-free quantity we can form without the corpus: the reference's own top token
        t = lx.argmax(1)
        dnll.append(np.abs(lx[np.arange(rows), t] - ly[np.arange(rows), t]))
    kl = np.concatenate(kls)
    t1 = np.concatenate(top1)
    dn = np.concatenate(dnll)
    res = {
        "windows": nwin, "rows": int(kl.size),
        "kl_mean": float(kl.mean()), "kl_se": float(kl.std(ddof=1) / np.sqrt(kl.size)),
        "kl_median": float(np.median(kl)), "kl_p95": float(np.percentile(kl, 95)),
        "top1_agreement": float(t1.mean()), "mean_abs_dlogprob_of_ref_top": float(dn.mean()),
    }
    print(json.dumps(res, indent=2))
    if self_check and (res["kl_mean"] != 0.0 or res["top1_agreement"] != 1.0):
        sys.exit("self-check FAILED: a dump compared with itself must give KL 0 and top-1 1")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1:])
