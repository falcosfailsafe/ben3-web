"""Derive smaller ONNX variants from the simplified fp32 export.

Usage: python -I make_variants.py <fp32.onnx>
Writes:
  *_fp16.onnx   fp16 weights AND fp16 compute, fp32 I/O (WebGPU with shader-f16)
  *_fp16w.onnx  fp16 weights on disk, Cast to fp32 at load, fp32 compute (any backend)
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxconverter_common import float16

src = Path(sys.argv[1]).resolve()
stem = src.name.replace("_fp32.onnx", "")

model = onnx.load(str(src))
print("inputs", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])
print("outputs", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])

fp16 = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
dst = src.with_name(f"{stem}_fp16.onnx")
onnx.save(fp16, str(dst))
print(dst.name, f"{dst.stat().st_size/1e6:.1f}MB")

# fp16 storage only: weights are widened back to fp32 by a Cast that ORT folds at session init.
m = onnx.load(str(src))
new_inits, casts, worst = [], [], 0.0
for init in m.graph.initializer:
    if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 1024:
        arr = numpy_helper.to_array(init)
        half = arr.astype(np.float16)
        worst = max(worst, float(np.abs(half.astype(np.float32) - arr).max()))
        new_inits.append(numpy_helper.from_array(half, init.name + "_fp16"))
        casts.append(helper.make_node("Cast", [init.name + "_fp16"], [init.name], to=TensorProto.FLOAT, name=init.name + "_widen"))
    else:
        new_inits.append(init)
del m.graph.initializer[:]
m.graph.initializer.extend(new_inits)
nodes = list(m.graph.node)
del m.graph.node[:]
m.graph.node.extend(casts + nodes)
dst = src.with_name(f"{stem}_fp16w.onnx")
onnx.save(m, str(dst))
print(dst.name, f"{dst.stat().st_size/1e6:.1f}MB", f"casts={len(casts)} worst_weight_err={worst:.2e}")
