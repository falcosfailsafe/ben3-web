# BEN3 in the browser

Background removal with [BEN3](https://huggingface.co/PramaLLC/BEN3) running
entirely in the browser from a static page. There is no server: the image
never leaves the device.

**Live demo: https://falcosfailsafe.github.io/ben3-web/**

Unofficial conversion. Not affiliated with or endorsed by Prama LLC.

## What it does

The page loads an ONNX conversion of the open BEN3 model with
[onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) and runs it
on WebGPU or on multi-threaded WebAssembly. Drop, paste or pick an image, and
download the cut-out as a PNG.

The first run downloads 217 MB of weights. They are verified against a
SHA-256 and kept in the browser's Cache Storage, so later visits start from
disk.

This is the open BEN3 model only, which produces three candidate masks and
picks one. The fusion network behind the hosted BEN3 product is not released,
so results here are below that product.

## Options

| Option | Values | Notes |
|---|---|---|
| Backend | WebGPU, WASM | WebGPU is the default when the browser offers it. |
| Input size | 1024, 768, 512 | The model was trained at 1024. Smaller is faster and uses less memory. |
| Weights | `fp16w`, `fp16` | Both are 217 MB. `fp16w` computes in float32 and runs anywhere. `fp16` computes in float16 and needs WebGPU with `shader-f16`. |

URL parameters set the same options: `?backend=wasm&size=768&variant=fp16w`.
`?nosw` skips the service worker and leaves WASM on one thread.

## Measurements

Warm inference on an Intel i5-14600, headless Chromium, onnxruntime-web
1.31.1, `fp16w` weights. Model output is compared with the original PyTorch
model at 1024.

| Input size | WASM, 8 threads | WASM, 1 thread | IoU against PyTorch at 1024 |
|---|---|---|---|
| 1024 | 12.7 s | not measured | 0.996 to 0.999 |
| 768 | 6.6 s | 29.6 s | 0.980 to 0.996 |
| 512 | 2.4 s | 11.6 s | 0.984 to 0.994 on three images, 0.62 on a busy street scene |

IoU ranges cover four test images. Native ONNX Runtime peaks at 4.4 GB of
memory at 1024, 2.5 GB at 768 and 1.4 GB at 512. Expect the browser to need a
similar amount.

Not yet measured:

- **WebGPU on a real GPU.** It has only been run on a software adapter
  (SwiftShader), where the output matches WASM but the timing means nothing.
- **The `fp16` weights.** They need `shader-f16`, which the software adapter
  lacks. They load and run in native ONNX Runtime.
- Firefox, Safari and phones.

## How the static hosting works

**Weights.** GitHub rejects files over 100 MB. The weights for each flavour
are stored once as an ONNX external-data file, shared by the three input
sizes and split into 32 MiB pieces. `models/manifest.json` lists the pieces.
The page fetches them in parallel, checks the SHA-256 of the whole and hands
the buffer to onnxruntime-web as `externalData`. Six model configurations
take 418 MB in total.

**Threads.** Multi-threaded WebAssembly needs cross-origin isolation, which
needs two response headers that GitHub Pages cannot set. `sw.js` is a small
service worker that adds them to same-origin responses. The page registers it
and reloads once on the first visit.

## Run locally

```sh
python -I tools/serve.py . 8000
```

Then open http://127.0.0.1:8000/.

## Rebuild the models

Python 3.12 with `tools/requirements.txt`. The upstream checkpoint and
`ben3.py` are executed during export, so fetch them from the pinned revision
into a directory of their own.

```sh
hf download PramaLLC/BEN3 --revision 8fcb663279a0865e4a038defec02d1c84dc7f4c5 --local-dir upstream

for S in 1024 768 512; do
  python -I tools/export_onnx.py upstream out $S
  mv out/ben3_${S}_fp32.onnx out/raw_${S}.onnx
  onnxslim out/raw_${S}.onnx out/ben3_${S}_fp32.onnx
  rm out/raw_${S}.onnx
  python -I tools/make_variants.py out/ben3_${S}_fp32.onnx
done

python -I tools/pack_web.py out models
python -I tools/verify_pack.py out models scratch
```

`tools/parity.py` compares each ONNX file with the PyTorch model on a
directory of images. `tools/rss.py` reports peak memory and latency.

Plain int8 dynamic quantisation was tried and is not usable: IoU against the
original falls to between 0.11 and 0.22.

## Licences

- Page and scripts: MIT, see `LICENSE`.
- Model weights: BEN3 by Prama LLC, MIT according to the model card, with a
  DINOv3 encoder from Meta under the DINOv3 License. See `models/NOTICE.md`
  and `LICENSE-DINOv3.md`. The DINOv3 License carries use restrictions.
- Runtime: ONNX Runtime Web by Microsoft, MIT. See `ort/NOTICE.md`.
