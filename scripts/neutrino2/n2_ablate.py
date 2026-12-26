"""Matched ablation (#2498, allowed by James 2026-12-26): writes a LOCAL, never-published copy of the Neutrino-2 server weights
with DATA-ONLY edits, recomputing the per-entry SHA-256s and the compressed-header SHA-256. No binary is modified.
The copy must stay out of git and be deleted after use.

  python n2_ablate.py <src server .weights, or "hf" for the HF cache file> <dst> <mode>
  mode: experts_off  - every expert `gu::alpha` / `dn::alpha` (f16 per-row scale) set to 0, so every routed expert outputs 0.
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

def selected(e):
    g, n = e[0][0], e[0][1]
    if mode == "experts_off": return g.startswith("L") and n in ("gu::alpha", "dn::alpha")
    raise SystemExit("unknown mode " + mode)

print("copying", src, "->", dst, flush=True)
shutil.copyfile(src, dst)
new_json = hjson
n_edit = 0
with open(dst, "r+b") as f:
    for e, off in zip(h["entries"], offs):
        if not selected(e): continue
        nb, old_sha = e[1], e[2]
        zero = bytes(nb)
        f.seek(off); f.write(zero)
        new_sha = hashlib.sha256(zero).hexdigest()
        assert new_json.count(old_sha.encode()) == 1, old_sha
        new_json = new_json.replace(old_sha.encode(), new_sha.encode())   # same length, header bytes otherwise identical
        n_edit += 1
    z = zlib.compress(new_json, 9)
    assert 44 + len(z) <= hb, "recompressed header does not fit"
    f.seek(8); f.write(struct.pack("<I", len(z))); f.write(hashlib.sha256(z).digest())
    f.seek(44); f.write(z); f.write(bytes(hb - 44 - len(z)))
print("edited entries", n_edit, "header zlen", zlen, "->", len(z), flush=True)
