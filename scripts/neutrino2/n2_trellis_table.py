#!/usr/bin/env python3
"""Regenerate the Neutrino-2 trellis state-to-code table (#2498) from a crafted-payload probe run.

The output is src/DotLLM.Models/Neutrino2/Data/neutrino2-trellis-code.bin, 65,536 little-endian u16. State s maps to
code = r<<14 | sg<<10 | j, which decodes as signs(sg) * rotl(lut[j], r) / 32 (see Neutrino2Codecs.TrellisCodeword).
The method and its licence status are in docs/NEUTRINO2_FORMAT.md, "The trellis hash: measured from the runtime".

Pipeline:
  1. n2_ablate.py probev=<spec.npz>   builds a data-edited local copy of the server weights. Expert alphas are zeroed, and
                                      o/v sc and eora_A are zeroed. Crafted embed-tail payloads have tail_al = 1. Run on the
                                      oracle box and delete the copy afterwards.
  2. n2_probe.py                       runs the fermion runtime on that copy and saves raw f16 logits over the 32,768 nf4 head
                                      rows at every position (probe-out.npy), plus the token sequence (probe-tokens.json).
  3. this script, ref-stats            computes per-state reference statistics from the pre-QAD Inkling-2-Mini NVFP4 GGUF. They
                                      are used only to break ties between near-equidistant codewords. Takes about an hour.
  4. this script, build                runs a least-squares readout of the hidden state, embed-space rows and per-state means,
                                      then assigns each state its nearest codeword in the 65,536-codeword family, breaks ties
                                      with the reference, writes the table and prints its SHA-256.

Runtime outputs are used only to decode this model (Fermion Community License 1.1, James's rulings of 2026-12-25 and
2026-12-26). Never commit probe outputs or edited weight copies.

  python n2_trellis_table.py ref-stats --out ref-stats.npz
  python n2_trellis_table.py build --probe probe-out.npy --tokens probe-tokens.json --spec spec.npz \
      --ref-stats ref-stats.npz --out neutrino2-trellis-code.bin
"""
import argparse, glob, hashlib, json, os, struct, sys, zlib

import numpy as np

PINNED_SHA = "ccd348ae7dae39b0ad8407208dfc8ed6c1fb1da57615c52a2bc4d327c348e2ab"
LM8 = np.array([0.1284, 0.3881, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326])
LM16 = np.concatenate([-LM8[::-1], LM8])   # nf4 Lloyd-Max levels


def hf_file(repo, name):
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    hits = glob.glob(os.path.join(hub, f"models--{repo.replace('/', '--')}", "snapshots", "*", name))
    if not hits:
        sys.exit(f"{repo}/{name} not in the HF cache ({hub})")
    return os.path.realpath(hits[0])


class Mac:
    """FV51MAC1: magic, u64 JSON length, JSON (entries carry offset/nbytes/dtype/shape)."""
    def __init__(self, path):
        self.f = open(path, "rb")
        assert self.f.read(8) == b"FV51MAC1"
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.ent = {e["name"]: e for e in json.loads(self.f.read(n))["entries"]}

    def arr(self, name):
        e = self.ent[name]; self.f.seek(e["offset"]); b = self.f.read(e["nbytes"])
        return np.frombuffer(b, np.dtype(e["dtype"])).reshape(e["shape"])


class Server:
    """FERMV510: magic, u32 zlib length, SHA-256, zlib JSON at 44; payloads back to back from header_bytes."""
    def __init__(self, path):
        self.f = open(path, "rb")
        h = self.f.read(44); assert h[:8] == b"FERMV510"
        hdr = json.loads(zlib.decompress(self.f.read(struct.unpack("<I", h[8:12])[0])))
        self.ent, off = {}, hdr["header_bytes"]
        for (g, n, kind, dt, *x), nb, _sha in hdr["entries"]:
            self.ent[(g, n)] = dict(dt=dt, x=x[0] if x else None, nb=nb, off=off); off += nb

    def raw(self, g, n):
        e = self.ent[(g, n)]; self.f.seek(e["off"]); return self.f.read(e["nb"])

    def arr(self, g, n):
        e = self.ent[(g, n)]; return np.frombuffer(self.raw(g, n), np.dtype(e["dt"])).reshape(e["x"])


def hadamard(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def r51(mac, sg_name, q_name, norm):
    sg = mac.arr(sg_name).astype(np.float64); q = mac.arr(q_name).astype(np.float64)
    n = sg.size; k = q.shape[0]
    return np.kron(q, hadamard(n // k) / norm(n // k)) * sg[None, :]


def family(lut):
    """All 65,536 codewords, ordered (rotation, sign mask) outer and LUT row inner: index = (r*16 + sg)*1024 + j."""
    out = []
    for r in range(4):
        for sg in range(16):
            s = np.array([-1 if (sg >> (3 - e)) & 1 else 1 for e in range(4)])
            out.append(np.roll(lut, -r, axis=1) * s)
    return np.concatenate(out)


def nearest2(x, book, chunk=2048):
    cn = (book ** 2).sum(1); best = np.empty(len(x), np.int64); d1 = np.empty(len(x)); d2 = np.empty(len(x))
    for s0 in range(0, len(x), chunk):
        xs = x[s0:s0 + chunk]; dd = cn[None, :] - 2 * xs @ book.T; o = np.argsort(dd, axis=1)[:, :2]
        rr = np.arange(len(o)); ff = (xs ** 2).sum(1)
        best[s0:s0 + chunk] = o[:, 0]
        d1[s0:s0 + chunk] = np.sqrt(np.maximum(dd[rr, o[:, 0]] + ff, 0))
        d2[s0:s0 + chunk] = np.sqrt(np.maximum(dd[rr, o[:, 1]] + ff, 0))
    return best, d1, d2


def states(bits, rate, steps=144):
    """16-bit tail-biting window ending at bit (t+1)*rate, MSB first, for every step of every block (bits: ..., nbits)."""
    n = bits.shape[-1]
    idx = (((np.arange(steps) + 1) * rate - 16)[:, None] + np.arange(16)[None, :]) % n
    return (bits[..., idx].astype(np.int64) * (1 << np.arange(15, -1, -1))).sum(-1)


def cmd_ref_stats(a):
    import gguf
    from gguf.quants import dequantize
    mac = Mac(hf_file("FermionResearch/Neutrino-2", "neutrino-2-mac.weights"))
    srv = Server(hf_file("FermionResearch/Neutrino-2", "neutrino-2-server.weights"))
    rd = gguf.GGUFReader(hf_file("ggml-org/Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf"))
    tens = {t.name: t for t in rd.tensors}
    hold = {5, 11, 17, 23}   # held-out layers (Neutrino2RealFileTests)
    S = np.zeros((9, 65536, 4)); C = np.zeros((9, 65536))
    for l in range(24):
        if l in hold:
            continue
        L = f"L{l:02d}"
        for kind, g, (N, K) in [("gu", "ffn_gate_up_exps", (2304, 2304)), ("dn", "ffn_down_exps", (2304, 1152))]:
            rot = r51(mac, f"{L}.sg.{kind}", f"{L}.Q.{kind}", np.sqrt)
            rates = srv.arr(L, f"{kind}::rates")
            t = tens[f"blk.{l}.{g}.weight"]; shp = [int(x) for x in reversed(t.shape)][1:]
            for e in range(0, 128, 10):
                r = int(rates[e]); rank = int((rates[:e] == r).sum()); nb = N * K // 576; bb = 144 * r // 8
                P = srv.raw(L, f"{kind}::p_r{r}")[rank * nb * bb:(rank + 1) * nb * bb]
                bits = np.unpackbits(np.frombuffer(P, np.uint8).reshape(nb, -1), axis=1, bitorder="big")
                st = states(bits, r).reshape(N, K // 4).ravel()
                W = dequantize(np.ascontiguousarray(t.data[e]), t.tensor_type).reshape(shp).astype(np.float32).astype(np.float64)
                Wp = W @ rot.T; Wp /= np.sqrt((Wp ** 2).mean(1, keepdims=True))
                Y = Wp.reshape(-1, 4)
                C[r] += np.bincount(st, minlength=65536)
                for d in range(4):
                    S[r, :, d] += np.bincount(st, Y[:, d], 65536)
            print(L, kind, "min count", C.sum(0).min(), flush=True)
    np.savez(a.out, S=S, C=C)


def cmd_build(a):
    mac = Mac(hf_file("FermionResearch/Neutrino-2", "neutrino-2-mac.weights"))
    srv = Server(hf_file("FermionResearch/Neutrino-2", "neutrino-2-server.weights"))
    unit = lambda m: 16.0
    Th = r51(mac, "head.sg", "head.Q", unit); Te = r51(mac, "embed.sg", "embed.Q", unit)

    # 1. Hidden state per position: invert the final softcap, least squares over the 32,768 nf4 head rows (server blob, row-major).
    hb = srv.raw("head", "vocab_v51")
    p = np.frombuffer(hb, np.uint8, 32768 * 1152, 50000).reshape(32768, 1152)
    sc = np.frombuffer(hb, "<f2", 32768 * 18, 50000 + 32768 * 1152).astype(np.float64).reshape(32768, 18)
    q = np.empty((32768, 2304), np.uint8); q[:, 0::2] = p & 15; q[:, 1::2] = p >> 4
    H = (LM16[q] * np.repeat(sc, 128, axis=1)).astype(np.float32); del q
    Lg = np.load(a.probe).astype(np.float32)
    R = 30 * np.arctanh(np.clip(Lg / 30, -0.9999, 0.9999))
    Y = np.linalg.lstsq(H, R.T, rcond=None)[0].T
    rel = np.linalg.norm((H @ Y.T).T - R, axis=1) / np.linalg.norm(R, axis=1)
    print("readout residual: median", float(np.median(rel)), flush=True)
    out = (Y @ Th).astype(np.float32).astype(np.float64)

    # 2. Crafted tail rows in the embed's rotated space, unit RMS (tail_al = 1), reshaped to (row, block, step, 4).
    seq = np.array(json.load(open(a.tokens))["tokens"])
    gam = mac.arr("side.embed_tokens.embed_norm.weight").astype(np.float64) * mac.arr("side.norm.weight").astype(np.float64)
    spec = np.load(a.spec); craft = {int(t): k for k, t in enumerate(spec["tokens"])}
    pos = np.array([i for i, t in enumerate(seq) if int(t) in craft]); kk = np.array([craft[int(seq[i])] for i in pos])
    E = (Te @ (out[pos] / gam).T).T; E /= np.sqrt((E ** 2).mean(1, keepdims=True))
    V = E.reshape(len(pos), 4, 144, 4).astype(np.float32).astype(np.float64)
    bits = np.unpackbits(spec["payload"][kk].reshape(len(pos), 4, 126), axis=2, bitorder="big")
    K = states(bits, 7)

    # 3. Mean codeword per state, and the global scale (refit against the Mac vocab_cb128k subset).
    def means(sel):
        k = K[sel].ravel(); v = V[sel].reshape(-1, 4); c = np.bincount(k, minlength=65536)
        return np.stack([np.bincount(k, v[:, d], 65536) for d in range(4)], 1) / c[:, None], c
    m, cnt = means(np.ones(len(pos), bool))
    if (cnt == 0).any():
        sys.exit(f"{int((cnt == 0).sum())} states never observed: probe more rows")
    cb = mac.arr("vocab_cb128k").astype(np.float64); s0 = 0.8857
    for _ in range(5):
        b = nearest2(m / s0, cb, 4096)[0]; s0 = (m * cb[b]).sum() / (cb[b] ** 2).sum()
    print("global scale", s0)
    # The 1.017 factor is the residual gain measured once the full 65,536-codeword family was in use (first run).
    f = m / s0 * 32 * 1.017

    # 4. Nearest codeword in the full family. States whose two nearest codewords are within 1.5 int8 units are ambiguous;
    #    give each an unused code, closest to the reference's per-state mean, so that the map stays a bijection.
    CV = family(mac.arr("vocab_lut_i8").astype(np.float64)); CE = family(mac.arr("exp_lut_i8").astype(np.float64)) / 32
    code, d1, d2 = nearest2(f, CV)
    amb = d2 < 1.5
    st = np.load(a.ref_stats); zs = st["S"].sum(0) / np.maximum(st["C"].sum(0), 1)[:, None] * (1 / 0.7828)
    used = np.zeros(65536, bool); used[code[~amb]] = True
    opts = []
    for i in np.nonzero(amb)[0]:
        d = np.sqrt(((CV - f[i]) ** 2).sum(1))
        for k in np.nonzero(d < d1[i] + 0.6)[0]:
            if not used[k]:
                opts.append((((CE[k] - zs[i]) ** 2).sum(), i, k))
    opts.sort(); final = code.copy(); done = set()
    for _e, i, k in opts:
        if i in done or used[k]:
            continue
        final[i] = k; used[k] = True; done.add(i)
    left = [i for i in np.nonzero(amb)[0] if i not in done]
    for i, k in zip(left, np.nonzero(~used)[0]):
        final[i] = k
    print("ambiguous", int(amb.sum()), "left after tie-break", len(left), "distinct", len(np.unique(final)))

    # 5. Held-out check: the two halves of the probe rows must agree on every state that is unambiguous in both.
    A = np.arange(len(pos)) < len(pos) // 2
    (mA, cA), (mB, cB) = means(A), means(~A)
    bA, _, eA = nearest2(np.nan_to_num(mA) / s0 * 32 * 1.017, CV); bB, _, eB = nearest2(np.nan_to_num(mB) / s0 * 32 * 1.017, CV)
    ok = (eA >= 1.5) & (eB >= 1.5) & (cA > 0) & (cB > 0)
    print("held-out halves agree on", int(ok.sum()), "states:", float((bA == bB)[ok].mean()))

    tbl = ((final // 1024 // 16) << 14) | ((final // 1024 % 16) << 10) | (final % 1024)
    data = tbl.astype("<u2").tobytes(); open(a.out, "wb").write(data)
    sha = hashlib.sha256(data).hexdigest()
    print("wrote", a.out, "sha256", sha, "(matches the committed table)" if sha == PINNED_SHA else "(differs from the committed table)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref-stats"); r.add_argument("--out", required=True)
    b = sub.add_parser("build")
    for n in ("probe", "tokens", "spec", "ref-stats", "out"):
        b.add_argument("--" + n, required=True)
    a = ap.parse_args()
    {"ref-stats": cmd_ref_stats, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
