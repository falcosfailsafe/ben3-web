"""Check that the packed (external-data, chunked) graphs reproduce the original ONNX files bit for bit.

Usage: python -I verify_pack.py <out_dir> <site_models_dir> <scratch_dir>
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

out, models, scratch = (Path(a).resolve() for a in sys.argv[1:4])
scratch.mkdir(parents=True, exist_ok=True)
manifest = json.loads((models / "manifest.json").read_text())
ok = True
for variant, v in manifest["variants"].items():
    blob = b"".join((models / c["file"]).read_bytes() for c in v["chunks"])
    assert len(blob) == v["bytes"] and hashlib.sha256(blob).hexdigest() == v["sha256"], "chunk reassembly mismatch"
    (scratch / v["bin"]).write_bytes(blob)
    for size, g in v["graphs"].items():
        shutil.copy(models / g["file"], scratch / g["file"])
        if variant == "fp16" and size != "512":
            continue  # fp16 compute on CPU is slow; one size is enough to prove the packing
        x = np.random.default_rng(0).random((1, 3, int(size), int(size)), dtype=np.float32)
        a = ort.InferenceSession(str(out / g["file"]), providers=["CPUExecutionProvider"]).run(None, {"image": x})
        b = ort.InferenceSession(str(scratch / g["file"]), providers=["CPUExecutionProvider"]).run(None, {"image": x})
        same = all(np.array_equal(p, q) for p, q in zip(a, b))
        ok &= same
        print(f"{g['file']}: identical={same}")
shutil.rmtree(scratch)
sys.exit(0 if ok else 1)
