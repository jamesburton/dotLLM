"""Write an F32-weights copy of an mmproj GGUF (Q8_0 / F16 matrices dequantised) for the noise-floor control."""
import sys
import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q
from gguf.quants import dequantize

src, dst = sys.argv[1:3]
r = GGUFReader(src)
w = GGUFWriter(dst, "clip")
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        sub = f.types[-1]
        vals = f.contents()
        w.add_array(k, vals)
    elif t == gguf.GGUFValueType.STRING:
        w.add_string(k, f.contents())
    elif t == gguf.GGUFValueType.BOOL:
        w.add_bool(k, f.contents())
    elif t == gguf.GGUFValueType.FLOAT32:
        w.add_float32(k, f.contents())
    elif t == gguf.GGUFValueType.UINT32:
        w.add_uint32(k, f.contents())
    elif t == gguf.GGUFValueType.INT32:
        w.add_int32(k, f.contents())
    elif t == gguf.GGUFValueType.UINT64:
        w.add_uint64(k, f.contents())
    elif t == gguf.GGUFValueType.FLOAT64:
        w.add_float64(k, f.contents())
    else:
        raise SystemExit(f"unhandled kv {k} {t}")
for t in r.tensors:
    d = t.data
    if t.tensor_type in (Q.Q8_0,):
        d = dequantize(d, t.tensor_type)
    d = np.asarray(d, dtype=np.float32)
    w.add_tensor(t.name, d)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("ok")
