"""Pack ONNX variants for static hosting with a per-file size cap (GitHub: 100 MB).

Usage: python -I pack_web.py <out_dir> <site_models_dir> [chunk_mib]

For each precision (fp16w, fp16) the weights of all input sizes are stored once, content-addressed,
in a single external-data blob that is split into chunks. Each input size then only needs a small
graph file, and switching sizes in the page reuses the already-downloaded weights.

Writes:  ben3_<size>_<variant>.onnx   graph with external-data references
         ben3_<variant>.bin.NNN       weight chunks
         manifest.json                chunk list, sizes and sha256 per blob
"""
import hashlib
import json
import sys
from pathlib import Path

import onnx
from onnx import TensorProto

src = Path(sys.argv[1]).resolve()
dst = Path(sys.argv[2]).resolve()
chunk = int(sys.argv[3]) * 2**20 if len(sys.argv) > 3 else 32 * 2**20
dst.mkdir(parents=True, exist_ok=True)
SIZES = (1024, 768, 512)
MIN_EXTERNAL = 4096  # bytes; smaller tensors stay inline in the graph
manifest = {"sizes": list(SIZES), "variants": {}}

for variant in ("fp16w", "fp16"):
    bin_name = f"ben3_{variant}.bin"
    blob = bytearray()
    seen = {}
    graphs = {}
    for size in SIZES:
        model = onnx.load(str(src / f"ben3_{size}_{variant}.onnx"))
        shared = own = 0
        for init in model.graph.initializer:
            raw = init.raw_data
            if len(raw) < MIN_EXTERNAL:
                continue
            key = hashlib.sha256(raw).digest()
            if key in seen:
                offset = seen[key]
                shared += len(raw)
            else:
                pad = (-len(blob)) % 64
                blob.extend(b"\0" * pad)
                offset = len(blob)
                blob.extend(raw)
                seen[key] = offset
                own += len(raw)
            length = len(raw)
            init.ClearField("raw_data")
            init.data_location = TensorProto.EXTERNAL
            del init.external_data[:]
            for k, v in (("location", bin_name), ("offset", str(offset)), ("length", str(length))):
                e = init.external_data.add()
                e.key, e.value = k, v
        name = f"ben3_{size}_{variant}.onnx"
        onnx.save(model, str(dst / name))
        graphs[str(size)] = {"file": name, "bytes": (dst / name).stat().st_size}
        print(f"{name}: graph {(dst / name).stat().st_size/1e6:.2f} MB, new weights {own/1e6:.1f} MB, reused {shared/1e6:.1f} MB")
    for old in dst.glob(f"{bin_name}.*"):
        old.unlink()
    chunks = []
    for i in range(0, len(blob), chunk):
        part = bytes(blob[i:i + chunk])
        cname = f"{bin_name}.{i // chunk:03d}"
        (dst / cname).write_bytes(part)
        chunks.append({"file": cname, "bytes": len(part)})
    manifest["variants"][variant] = {
        "bin": bin_name,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "chunks": chunks,
        "graphs": graphs,
    }
    print(f"{bin_name}: {len(blob)/1e6:.1f} MB in {len(chunks)} chunks")

(dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
