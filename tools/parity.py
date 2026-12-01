"""Compare ONNX variants against the upstream PyTorch pipeline on real images.

Usage: python -I parity.py <upstream_dir> <out_dir> <images_dir> <results_dir> [size]
"""
import json
import sys
import time
from pathlib import Path

upstream = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
images_dir = Path(sys.argv[3]).resolve()
results_dir = Path(sys.argv[4]).resolve()
size = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
sys.path.insert(0, str(upstream))

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from ben3 import BEN3  # noqa: E402

results_dir.mkdir(parents=True, exist_ok=True)
ben = BEN3(str(upstream / "ben3.pth"), device="cpu", image_size=size)
images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def preprocess(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    r = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)
    return (r.transpose(2, 0, 1)[None].astype(np.float32) / 255.0), rgb


ref = {}
torch_times = []
for p in images:
    x, rgb = preprocess(p)
    with torch.inference_mode():
        t = time.time()
        m = ben.forward(torch.from_numpy(x))
        torch_times.append(time.time() - t)
    ref[p.name] = m[0].numpy()
    fg, mask = ben.inference(Image.open(p))
    fg.save(results_dir / f"{p.stem}_{size}_torch_fg.png")
    mask.save(results_dir / f"{p.stem}_{size}_torch_mask.png")
print(f"torch cpu: median {np.median(torch_times):.2f}s/img")

summary = {"size": size, "torch_cpu_s": float(np.median(torch_times)), "variants": {}}
for variant in sorted(out_dir.glob(f"ben3_{size}_*.onnx")):
    so = ort.SessionOptions()
    t = time.time()
    try:
        sess = ort.InferenceSession(str(variant), so, providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001
        print(variant.name, "LOAD FAILED", str(e)[:300])
        summary["variants"][variant.name] = {"error": str(e)[:300]}
        continue
    load_s = time.time() - t
    maes, maxes, ious, times, picks = [], [], [], [], []
    for p in images:
        x, rgb = preprocess(p)
        t = time.time()
        mask, scores = sess.run(None, {"image": x})
        times.append(time.time() - t)
        m = mask[0, 0]
        r = ref[p.name]
        maes.append(float(np.abs(m - r).mean()))
        maxes.append(float(np.abs(m - r).max()))
        a, b = m > 0.5, r > 0.5
        ious.append(float((a & b).sum() / max((a | b).sum(), 1)))
        picks.append(int(scores[0].argmax()))
        h, w = rgb.shape[:2]
        alpha = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = (alpha.clip(0, 1) * 255).round().astype(np.uint8)
        tag = variant.stem.split("_")[-1]
        Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(results_dir / f"{p.stem}_{size}_{tag}_fg.png")
    row = {
        "size_mb": round(variant.stat().st_size / 1e6, 1),
        "load_s": round(load_s, 2),
        "median_s": round(float(np.median(times)), 2),
        "mae_vs_torch": round(float(np.mean(maes)), 5),
        "max_abs_diff": round(float(np.max(maxes)), 4),
        "min_iou": round(float(np.min(ious)), 4),
        "picks": picks,
    }
    summary["variants"][variant.name] = row
    print(variant.name, row)

(results_dir / f"parity_{size}.json").write_text(json.dumps(summary, indent=2))
