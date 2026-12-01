"""Export the BEN3 open generator to ONNX with pre/post-processing baked in.

Usage: python -I export_onnx.py <upstream_dir> <out_dir> [size]

Graph contract:
  input  "image"  float32 [1,3,S,S], RGB in 0..1 (no mean/std normalisation)
  output "mask"   float32 [1,1,S,S], sigmoid alpha of the hypothesis picked by the score head
  output "scores" float32 [1,3], raw score-head logits
"""
import sys
import time
from pathlib import Path

upstream = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
size = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
sys.path.insert(0, str(upstream))

import torch
import torch.nn as nn
from ben3 import BEN3  # noqa: E402


class Wrapped(nn.Module):
    def __init__(self, ben):
        super().__init__()
        self.model = ben.model
        self.register_buffer("mean", ben._imagenet_mean.clone())
        self.register_buffer("std", ben._imagenet_std.clone())

    def forward(self, image):
        x = (image - self.mean) / self.std
        pred_masks, aux = self.model(x)
        pred_masks = torch.sigmoid(pred_masks)
        idx = aux.argmax(dim=1).view(-1, 1, 1, 1)
        idx = idx.expand(-1, 1, pred_masks.shape[2], pred_masks.shape[3])
        return torch.gather(pred_masks, 1, idx), aux


ben = BEN3(str(upstream / "ben3.pth"), device="cpu", image_size=size)
n_params = sum(p.numel() for p in ben.model.parameters())
n_enc = sum(p.numel() for p in ben.model.encoder.parameters())
print(f"params total={n_params/1e6:.1f}M encoder={n_enc/1e6:.1f}M head={(n_params-n_enc)/1e6:.1f}M")

wrapped = Wrapped(ben).eval()
dummy = torch.rand(1, 3, size, size)
with torch.inference_mode():
    t = time.time()
    ref_mask, ref_scores = wrapped(dummy)
    print(f"torch cpu forward {time.time()-t:.2f}s", tuple(ref_mask.shape), ref_scores)

out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / f"ben3_{size}_fp32.onnx"
t = time.time()
torch.onnx.export(
    wrapped,
    (dummy,),
    str(out),
    input_names=["image"],
    output_names=["mask", "scores"],
    opset_version=18,
    dynamo=False,
    do_constant_folding=True,
)
print(f"exported {out} in {time.time()-t:.1f}s size={out.stat().st_size/1e6:.1f}MB")
