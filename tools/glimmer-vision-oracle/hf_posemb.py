"""HF Muse Glimmer position-embedding resampling reproduced in numpy from transformers' vision_utils (no torch):
`_interpolation_axis_taps_weights(..., mode="bilinear", align_corners=False, padding="zeros")`, then (table[idx] * w).sum over the 4 taps.
Also the llama.cpp (clamped) variant, and border statistics.
usage: python -I hf_posemb.py <mmproj.gguf> <outdir> <name>:<gridW>x<gridH> ..."""
import sys, os
import numpy as np
from gguf import GGUFReader

def axis(n, side, zeros):
    i = np.arange(n, dtype=np.float32)
    src = (i + 0.5) * side / n - 0.5
    fl = np.floor(src)
    offs = np.arange(0, 2)
    raw = fl.astype(np.int64)[:, None] + offs
    taps = np.clip(raw, 0, side - 1)
    w = np.clip(1 - np.abs(src[:, None] - fl[:, None] - offs), 0, None)
    if zeros:
        w = w * ((raw >= 0) & (raw <= side - 1))
    return taps, w.astype(np.float32)

def resample(table, side, gw, gh, zeros):
    ht, hw = axis(gh, side, zeros); wt, ww = axis(gw, side, zeros)
    idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(gh, gw, 1, 4) if False else None
    out = np.zeros((gh, gw, table.shape[1]), np.float32)
    for a in range(2):
        for b in range(2):
            rows = ht[:, a][:, None] * side + wt[:, b][None, :]
            out += table[rows] * (hw[:, a][:, None] * ww[:, b][None, :])[:, :, None]
    return out.reshape(gh * gw, -1)

r = GGUFReader(sys.argv[1])
t = next(x for x in r.tensors if x.name == "v.position_embd.weight")
table = np.asarray(t.data, dtype=np.float32).reshape(-1, t.shape[0]) if t.shape[0] > t.shape[1] else np.asarray(t.data, dtype=np.float32)
side = int(round(table.shape[0] ** 0.5)); assert side * side == table.shape[0], table.shape
os.makedirs(sys.argv[2], exist_ok=True)
for spec in sys.argv[3:]:
    name, g = spec.split(":"); gw, gh = map(int, g.split("x"))
    hf = resample(table, side, gw, gh, True); ll = resample(table, side, gw, gh, False)
    hf.tofile(os.path.join(sys.argv[2], f"hf_posemb_{name}.f32")); ll.tofile(os.path.join(sys.argv[2], f"clamp_posemb_{name}.f32"))
    d = np.linalg.norm((hf - ll).reshape(gh, gw, -1), axis=2) / np.linalg.norm(ll.reshape(gh, gw, -1), axis=2)
    border = np.zeros((gh, gw), bool); border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    tot = np.linalg.norm(hf - ll) / np.linalg.norm(ll)
    print(f"{name} grid {gw}x{gh}: posemb relL2 total {tot:.3e}; border patches {border.sum()}/{gh*gw} mean {d[border].mean():.3e} max {d.max():.3e}; interior max {d[~border].max() if (~border).any() else 0:.3e}")
