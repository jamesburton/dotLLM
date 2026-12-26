"""Matched ablation (#2498, allowed by James 2026-12-26): writes a LOCAL, never-published copy of the Neutrino-2 server weights
with DATA-ONLY edits, recomputing the per-entry SHA-256s and the compressed-header SHA-256. No binary is modified.
The copy must stay out of git and be deleted after use.

  python n2_ablate.py <src server .weights, or "hf" for the HF cache file> <dst> <mode>
  mode: experts_off  - every expert `gu::alpha` / `dn::alpha` (f16 per-row scale) set to 0, so every routed expert outputs 0.
        probev=<spec.npz> - as probe=, and v_proj `sc` / `eora_A` zeroed too (attention output is then 0 at the source).
        probe=<spec.npz> - trellis-hash probe (#2498, allowed by James 2026-12-26): experts off as above, every attention
                           o_proj `sc` and `eora_A` set to 0 (attention adds nothing to the residual), and the embed tail rows
                           listed in the spec replaced by crafted trellis payloads (`rows` i64, `payload` u8 [n, 504], `alpha` f16
                           [n]). The final hidden state is then the token's own embedding row, so the runtime's logits expose the
                           codewords its decoder assigns to every crafted 16-bit state.
"""
import sys, json, zlib, hashlib, struct, shutil

src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
if src == "hf":
    from huggingface_hub import try_to_load_from_cache
    src = try_to_load_from_cache("FermionResearch/Neutrino-2", "neutrino-2-server.weights",
                                 revision="8b242b071c7ff77d34a57c42deb4450d36ce7c27")
with open(src, "rb") as f:
    pre = f.read(44)
    assert pre[:8] == b"FERMV510", pre[:8]
    zlen = struct.unpack("<I", pre[8:12])[0]
    zhdr = f.read(zlen)
assert hashlib.sha256(zhdr).digest() == pre[12:44], "source header hash mismatch"
hjson = zlib.decompress(zhdr)
h = json.loads(hjson)
hb = h["header_bytes"]

# entry offsets: payloads are sequential from header_bytes
offs, o = [], hb
for e in h["entries"]:
    offs.append(o); o += e[1]
assert o == h["total_bytes"], (o, h["total_bytes"])

import numpy as np
spec = np.load(mode.split("=", 1)[1]) if mode.startswith("probe") else None
KILL_V = mode.startswith("probev=")   # also zero every v_proj `sc` / `eora_A`, so attention outputs 0 whatever the o path does
# server embed vocab_v51 blob: 2-bit tiers[50000], t1 q|sc, t2 q|sc, tail payload [n_tail, 504], tail alpha f16, t0 (sums to the blob size)
TAIL_OFF, TAL_OFF, N_TAIL = 49005392, 125032784, 150848

def selected(e):
    g, n = e[0][0], e[0][1]
    experts = g.startswith("L") and n in ("gu::alpha", "dn::alpha")
    if mode == "experts_off": return experts
    if spec is not None:
        attn = (g.endswith(".o_proj.linear") or (KILL_V and g.endswith(".v_proj.linear"))) and n in ("sc", "eora_A")
        return experts or attn or (g == "embed" and n == "vocab_v51")
    raise SystemExit("unknown mode " + mode)

def edited(e, data):
    if not (e[0][0] == "embed" and e[0][1] == "vocab_v51"): return bytes(len(data))   # zeroed
    assert len(data) == TAL_OFF + 2 * N_TAIL + 58 * 2304 * 2
    b = bytearray(data)
    rows, pay, al = spec["rows"].astype(np.int64), spec["payload"].astype(np.uint8), spec["alpha"].astype("<f2")
    assert pay.shape == (rows.size, 504) and al.size == rows.size and rows.max() < N_TAIL
    for r, p, a in zip(rows, pay, al):
        b[TAIL_OFF + 504 * r:TAIL_OFF + 504 * (r + 1)] = p.tobytes()
        b[TAL_OFF + 2 * r:TAL_OFF + 2 * r + 2] = a.tobytes()
    return bytes(b)

print("copying", src, "->", dst, flush=True)
shutil.copyfile(src, dst)
new_json = hjson
n_edit = 0
with open(dst, "r+b") as f:
    for e, off in zip(h["entries"], offs):
        if not selected(e): continue
        nb, old_sha = e[1], e[2]
        f.seek(off); old = f.read(nb)
        assert hashlib.sha256(old).hexdigest() == old_sha, e[0][:2]
        new = edited(e, old)
        f.seek(off); f.write(new)
        new_sha = hashlib.sha256(new).hexdigest()
        assert new_json.count(old_sha.encode()) == 1, old_sha
        new_json = new_json.replace(old_sha.encode(), new_sha.encode())   # same length, header bytes otherwise identical
        n_edit += 1
    z = zlib.compress(new_json, 9)
    assert 44 + len(z) <= hb, "recompressed header does not fit"
    f.seek(8); f.write(struct.pack("<I", len(z))); f.write(hashlib.sha256(z).digest())
    f.seek(44); f.write(z); f.write(bytes(hb - 44 - len(z)))
print("edited entries", n_edit, "header zlen", zlen, "->", len(z), flush=True)
